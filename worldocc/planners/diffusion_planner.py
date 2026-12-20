"""DiffusionDrive (nuScenes branch) ported onto occupancy tokens.

Reference: ``third_party/DiffusionDrive-nusc`` (branch ``nusc``), i.e. the
SparseDrive-based ``V13MotionPlanningHead`` (CVPR 2025 Highlight,
"DiffusionDrive: Truncated Diffusion Model for End-to-End Autonomous
Driving").  We keep the *truncated diffusion planning policy* faithful and
replace only the perception conditioning:

    original                          this port
    ------------------------------    --------------------------------------
    SparseDrive det/map sparse        occupancy-token latent [128,50,50]
    queries + camera feature maps     -> dense BEV memory [256,50,50]
    camera DAF traj pooler            -> single-level BEV grid-sample pooler
    temporal instance queue           -> (single frame; temporal TODO)

Faithful pieces (see ``_*`` for line refs into the reference):
  * DDIM scheduler ``scaled_linear`` / ``prediction_type='sample'`` (vendored
    from diffusers so we do not depend on the broken ``diffusers`` import in
    the sparseworld env);
  * ``normalize_ego_fut_trajs`` / ``denormalize_ego_fut_trajs`` constants;
  * truncated training noise ``t ~ U[0, 40)`` and inference init ``t=8`` with
    the two-step truncated DDIM schedule ``roll_timesteps=[20, 0]``;
  * ``plan_pos_encoder`` (sine-embed 128 -> flatten -> linear 768->256);
  * ``time_mlp`` (SinusoidalPosEmb + 4x MLP + Mish);
  * ``TrajSparsePoint3DKeyPointsGenerator`` (5 fix heights, ground -1.84023);
  * plan anchors per command/mode; per-step deltas -> normalize -> noise;
  * the ``diff_operation_order`` stack
    ``[traj_pooler, self_attn, norm, agent_cross_gnn, norm, anchor_cross_gnn,
       norm, ffn, norm, modulation, diff_refine] * 2``
    with the same ``decouple_attn=True`` GNN/attention semantics;
  * ``V1ModulationLayer(if_global_cond=False, if_zeroinit_scale=False)``;
  * ``V4DiffMotionPlanningRefinementModule`` (reg + cls branches);
  * command-selected mode argmax -> cumulative trajectory.

Axis convention
---------------
The nuScenes reference stores per-step deltas as ``(lateral, forward)`` (its
``normalize`` divides axis 0 by 3 and maps axis 1 over ``[-0.5, 7.6]``; its
command is read from axis 0; ``planning_eval`` negates axis 0 before the ego
box test).  The WorldOcc data stores ``(forward, lateral)`` (see the loader's
``gt_ego_fut_trajs`` and ``simple_baselines.ego_mlp_command``).  We therefore
work internally in ``(lateral, forward)`` (``swap_axes=True``) so the reference
constants stay meaningful, and transpose back in :meth:`plan`.
"""
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------
# Reference hyper-parameters (diffusiondrive_small_stage2.py)
# --------------------------------------------------------------------------
EMBED_DIMS = 256
EGO_FUT_TS = 6            # 3 s @ 2 Hz
EGO_FUT_MODE = 6          # trajectory modes per command
CMD_MODES = 3             # RIGHT, LEFT, FORWARD
NUM_DET = 50              # top-k agent tokens kept by the reference
NUM_MAP = 10              # top-k map tokens kept by the reference
NUM_HEADS = 8
DROPOUT = 0.1
DECOUPLE_ATTN = True      # decouple_attn_motion
FFN_CHANNELS = EMBED_DIMS * 2

# occupancy tokenizer latent
BEV_C = 128
BEV_H = 50
BEV_W = 50
BEV_EXTENT = 40.0         # metres, x/y in [-40, 40]

# trajectory key-point generator (reference values)
FIX_HEIGHT = (0.0, 0.5, -0.5, 1.0, -1.0)
GROUND_HEIGHT = -1.84023

# truncated diffusion schedule
NUM_TRAIN_TIMESTEPS = 1000
TRUNC_TRAIN_T = 40        # training noise ~ U[0, 40)
TRUNC_INIT_T = 8          # inference init noise timestep
DIFF_STEP_NUM = 2         # truncated inference steps
DIFF_STEP_RATIO = 40.0 / DIFF_STEP_NUM       # -> roll_timesteps = [20, 0]

# normalization (reference constants; axis order is lateral, forward)
NORM_X_SCALE = 3.0        # lateral: x / 3, clamp(-1, 1)
NORM_Y_OFFSET = 0.5       # forward: (y + 0.5) / 8.1, clamp(0, 1), *2-1
NORM_Y_SCALE = 8.1


def linear_relu_ln(embed_dims, in_loops, out_loops, input_dims=None):
    """Reference ``projects/mmdet3d_plugin/models/blocks.py:linear_relu_ln``."""
    if input_dims is None:
        input_dims = embed_dims
    layers = []
    for _ in range(out_loops):
        for _ in range(in_loops):
            layers.append(nn.Linear(input_dims, embed_dims))
            layers.append(nn.ReLU(inplace=True))
            input_dims = embed_dims
        layers.append(nn.LayerNorm(embed_dims))
    return layers


def gen_sineembed_for_position(pos_tensor, hidden_dim=256):
    """Reference ``models/attention.py:gen_sineembed_for_position``."""
    half_hidden_dim = hidden_dim // 2
    scale = 2 * math.pi
    dim_t = torch.arange(half_hidden_dim, dtype=torch.float32,
                         device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / half_hidden_dim)
    x_embed = pos_tensor[..., 0] * scale
    y_embed = pos_tensor[..., 1] * scale
    pos_x = x_embed[..., None] / dim_t
    pos_y = y_embed[..., None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()),
                        dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()),
                        dim=-1).flatten(-2)
    return torch.cat((pos_y, pos_x), dim=-1)


class SinusoidalPosEmb(nn.Module):
    """Reference ``motion/modules/conditional_unet1d.py:SinusoidalPosEmb``."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class DDIMSchedulerLite(nn.Module):
    """Minimal, exact re-implementation of the diffusers DDIM scheduler used by
    the reference (``num_train_timesteps=1000``, ``scaled_linear``,
    ``prediction_type='sample'``, ``clip_sample=True``, ``timestep_spacing=
    'leading'``).  Vendored so we do not import ``diffusers`` (its import is
    broken by an old ``huggingface_hub`` in the sparseworld env)."""

    def __init__(self, num_train_timesteps=NUM_TRAIN_TIMESTEPS,
                 beta_start=0.0001, beta_end=0.02, prediction_type="sample",
                 clip_sample=True, clip_sample_range=1.0,
                 set_alpha_to_one=True, steps_offset=0,
                 timestep_spacing="leading"):
        super().__init__()
        self.num_train_timesteps = num_train_timesteps
        self.prediction_type = prediction_type
        self.clip_sample = clip_sample
        self.clip_sample_range = clip_sample_range
        self.steps_offset = steps_offset
        self.timestep_spacing = timestep_spacing
        self.num_inference_steps = None

        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5,
                               num_train_timesteps, dtype=torch.float32) ** 2
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.final_alpha_cumprod = (torch.tensor(1.0) if set_alpha_to_one
                                    else alphas_cumprod[0])

    def set_timesteps(self, num_inference_steps, device=None):
        self.num_inference_steps = num_inference_steps
        if self.timestep_spacing == "leading":
            step_ratio = self.num_train_timesteps // num_inference_steps
            timesteps = (np.arange(0, num_inference_steps) * step_ratio) \
                .round()[::-1].copy().astype(np.int64)
            timesteps += self.steps_offset
        else:
            step_ratio = self.num_train_timesteps / num_inference_steps
            timesteps = np.round(
                np.arange(self.num_train_timesteps, 0, -step_ratio)
            ).astype(np.int64) - 1
        self.timesteps = torch.from_numpy(timesteps).to(device)

    def add_noise(self, original_samples, noise, timesteps):
        ac = self.alphas_cumprod.to(original_samples.device,
                                    original_samples.dtype)
        timesteps = timesteps.to(original_samples.device)
        sqrt_alpha = ac[timesteps] ** 0.5
        sqrt_alpha = sqrt_alpha.flatten()
        while sqrt_alpha.dim() < original_samples.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
        sqrt_one_minus = (1 - ac[timesteps]) ** 0.5
        sqrt_one_minus = sqrt_one_minus.flatten()
        while sqrt_one_minus.dim() < original_samples.dim():
            sqrt_one_minus = sqrt_one_minus.unsqueeze(-1)
        return sqrt_alpha * original_samples + sqrt_one_minus * noise

    def _get_variance(self, timestep, prev_timestep):
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = (self.alphas_cumprod[prev_timestep]
                             if prev_timestep >= 0
                             else self.final_alpha_cumprod)
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        return (beta_prod_t_prev / beta_prod_t) * \
            (1 - alpha_prod_t / alpha_prod_t_prev)

    def step(self, model_output, timestep, sample, eta=0.0):
        prev_timestep = (timestep
                         - self.num_train_timesteps // self.num_inference_steps)
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = (self.alphas_cumprod[prev_timestep]
                             if prev_timestep >= 0
                             else self.final_alpha_cumprod)
        beta_prod_t = 1 - alpha_prod_t

        if self.prediction_type == "sample":
            pred_original_sample = model_output
            pred_epsilon = (sample - alpha_prod_t ** 0.5
                            * pred_original_sample) / beta_prod_t ** 0.5
        elif self.prediction_type == "epsilon":
            pred_original_sample = (sample - beta_prod_t ** 0.5
                                    * model_output) / alpha_prod_t ** 0.5
            pred_epsilon = model_output
        else:
            raise NotImplementedError(self.prediction_type)

        if self.clip_sample:
            pred_original_sample = pred_original_sample.clamp(
                -self.clip_sample_range, self.clip_sample_range)

        variance = self._get_variance(timestep, prev_timestep)
        std_dev_t = eta * variance ** 0.5
        pred_sample_direction = (1 - alpha_prod_t_prev
                                 - std_dev_t ** 2) ** 0.5 * pred_epsilon
        prev_sample = (alpha_prod_t_prev ** 0.5 * pred_original_sample
                       + pred_sample_direction)
        if eta > 0:
            prev_sample = prev_sample + std_dev_t * torch.randn_like(sample)
        return prev_sample, pred_original_sample


class TrajSparsePoint3DKeyPointsGenerator(nn.Module):
    """Reference ``motion_planning_head_v13.py:TrajSparsePoint3DKeyPointsGenerator``.

    ``anchor`` [B, M, ego_fut_ts, 2] -> key points [B, M, ego_fut_ts*5, 3]."""

    def __init__(self, ego_fut_ts, fix_height=FIX_HEIGHT,
                 ground_height=GROUND_HEIGHT):
        super().__init__()
        self.num_sample = ego_fut_ts
        self.fix_height = np.array(fix_height)
        self.ground_height = ground_height

    def forward(self, anchor):
        bs, num_anchor, _ = anchor.shape
        key_points = anchor.view(bs, num_anchor, self.num_sample, -1)
        offset = torch.zeros(
            [bs, num_anchor, self.num_sample, len(self.fix_height), 1, 2],
            device=anchor.device, dtype=anchor.dtype)
        key_points = offset + key_points[..., None, None, :]
        key_points = torch.cat(
            [key_points,
             key_points.new_full(key_points.shape[:-1] + (1,),
                                 fill_value=self.ground_height)],
            dim=-1)
        fix_height = key_points.new_tensor(self.fix_height)
        height_offset = key_points.new_zeros([len(fix_height), 2])
        height_offset = torch.cat([height_offset, fix_height[:, None]], dim=-1)
        key_points = key_points + height_offset[None, None, None, :, None]
        return key_points.flatten(2, 4)


class CrossAttention(nn.Module):
    """``MultiheadFlashAttention`` semantics (``models/attention.py:147``):
    positional encodings are *added* to query/key, and the output is a residual
    on the pre-pos query ``identity + dropout(attn)``."""

    def __init__(self, embed_dims, num_heads, dropout=DROPOUT):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dims, num_heads,
                                          dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key=None, value=None, query_pos=None,
                key_pos=None, key_padding_mask=None):
        if key is None:
            key = query
        if value is None:
            value = key
        identity = query
        if key_pos is None and query_pos is not None \
                and query_pos.shape == key.shape:
            key_pos = query_pos
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos
        out = self.attn(query, key, value, key_padding_mask=key_padding_mask)[0]
        return identity + self.dropout(out)


class GNN(nn.Module):
    """``graph_model`` / ``diff_graph_model`` wrapper.

    With ``decouple=True`` the reference concatenates ``(query, query_pos)`` and
    ``(key, key_pos)``, projects the value up to ``2*embed_dims``, runs the
    attention at ``2*embed_dims`` and projects back
    (``fc_before``/``fc_after``)."""

    def __init__(self, embed_dims, num_heads, dropout=DROPOUT, decouple=True):
        super().__init__()
        self.decouple = decouple
        d = embed_dims * 2 if decouple else embed_dims
        self.attn = CrossAttention(d, num_heads, dropout)
        if decouple:
            self.fc_before = nn.Linear(embed_dims, d, bias=False)
            self.fc_after = nn.Linear(d, embed_dims, bias=False)
        else:
            self.fc_before = nn.Identity()
            self.fc_after = nn.Identity()

    def forward(self, query, key=None, value=None, query_pos=None,
                key_pos=None, key_padding_mask=None):
        if self.decouple:
            if query_pos is not None:
                query = torch.cat([query, query_pos], dim=-1)
            if key is not None and key_pos is not None:
                key = torch.cat([key, key_pos], dim=-1)
            query_pos = key_pos = None
        if value is not None:
            value = self.fc_before(value)
        return self.fc_after(self.attn(query, key, value, query_pos, key_pos,
                                       key_padding_mask))


class AsymmetricFFN(nn.Module):
    """Reference ``models/blocks.py:AsymmetricFFN`` (pre-norm LN, 2 FCs)."""

    def __init__(self, in_channels=EMBED_DIMS, embed_dims=EMBED_DIMS,
                 feedforward_channels=FFN_CHANNELS, num_fcs=2,
                 ffn_drop=DROPOUT):
        super().__init__()
        self.pre_norm = nn.LayerNorm(in_channels)
        layers = []
        cur = in_channels
        for _ in range(num_fcs - 1):
            layers += [nn.Linear(cur, feedforward_channels), nn.ReLU(True),
                       nn.Dropout(ffn_drop)]
            cur = feedforward_channels
        layers += [nn.Linear(cur, embed_dims), nn.Dropout(ffn_drop)]
        self.layers = nn.Sequential(*layers)
        # reference resolves identity_fc on the *post-loop* in_channels
        self.identity_fc = (nn.Identity() if cur == embed_dims
                            else nn.Linear(in_channels, embed_dims))

    def forward(self, x):
        x = self.pre_norm(x)
        return self.identity_fc(x) + self.layers(x)


class V1ModulationLayer(nn.Module):
    """Reference ``diff_motion_blocks.py:V1ModulationLayer``."""

    def __init__(self, embed_dims=EMBED_DIMS, if_global_cond=False,
                 if_zeroinit_scale=False):
        super().__init__()
        self.if_global_cond = if_global_cond
        self.if_zeroinit_scale = if_zeroinit_scale
        in_dims = embed_dims * 2 if if_global_cond else embed_dims
        self.scale_shift_mlp = nn.Sequential(
            nn.Mish(), nn.Linear(in_dims, embed_dims * 2))

    def forward(self, traj_feature, time_embed, global_cond=None):
        if global_cond is not None:
            global_feature = torch.cat([global_cond, time_embed], axis=-1)
        else:
            global_feature = time_embed
        scale_shift = self.scale_shift_mlp(global_feature)
        scale, shift = scale_shift.chunk(2, dim=-1)
        return traj_feature * (1 + scale) + shift


class V4DiffMotionPlanningRefinementModule(nn.Module):
    """Reference ``diff_motion_blocks.py:V4DiffMotionPlanningRefinementModule``
    with ``if_zeroinit_reg=False`` (the stage-2 config value)."""

    def __init__(self, embed_dims=EMBED_DIMS, ego_fut_ts=EGO_FUT_TS,
                 ego_fut_mode=EGO_FUT_MODE):
        super().__init__()
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.plan_cls_branch = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 2), nn.Linear(embed_dims, 1))
        self.plan_reg_branch = nn.Sequential(
            nn.Linear(embed_dims, embed_dims), nn.ReLU(),
            nn.Linear(embed_dims, embed_dims), nn.ReLU(),
            nn.Linear(embed_dims, ego_fut_ts * 2))

    def forward(self, traj_feature):
        bs = traj_feature.shape[0]
        traj_feature = traj_feature.view(bs, 1, self.ego_fut_mode, -1)
        plan_cls = self.plan_cls_branch(traj_feature).squeeze(-1)
        plan_cls = plan_cls.repeat(1, 3, 1).reshape(bs, 1, -1)
        traj_delta = self.plan_reg_branch(traj_feature)
        plan_reg = traj_delta.reshape(bs, 1, self.ego_fut_mode,
                                      self.ego_fut_ts, 2)
        plan_reg = plan_reg.repeat(1, 3, 1, 1, 1).view(
            bs, 1, 3 * self.ego_fut_mode, self.ego_fut_ts, 2)
        return plan_reg, plan_cls


class BEVTrajPooler(nn.Module):
    """Single-level occupancy-BEV replacement for ``V1TrajPooler``.

    The reference pools 6 camera x 4 level features with a deformable
    aggregation at ``ego_fut_ts*5`` key points (5 heights per waypoint,
    weighted by the trajectory-query feature).  We keep the query-conditioned
    weighting and the 5-height key points but sample the dense occupancy BEV
    (single level) with bilinear ``grid_sample`` (``align_corners=True``,
    matching the tokenizer's BEV geometry).
    """

    def __init__(self, embed_dims=EMBED_DIMS, ego_fut_ts=EGO_FUT_TS,
                 bev_extent=BEV_EXTENT, bev_h=BEV_H, bev_w=BEV_W,
                 bev_axes="forward_lateral"):
        super().__init__()
        self.embed_dims = embed_dims
        self.ego_fut_ts = ego_fut_ts
        self.bev_extent = bev_extent
        self.bev_h, self.bev_w = bev_h, bev_w
        self.bev_axes = bev_axes          # which metric axis indexes W/H
        self.num_groups = NUM_HEADS
        self.num_pts = ego_fut_ts * len(FIX_HEIGHT)
        self.kps_generator = TrajSparsePoint3DKeyPointsGenerator(ego_fut_ts)
        self.weights_fc = nn.Linear(embed_dims, self.num_groups * self.num_pts)
        self.output_proj = nn.Linear(embed_dims, embed_dims)
        nn.init.constant_(self.weights_fc.bias, 0.0)

    def _norm(self, p, n):
        # tokenizer geometry: index = (p + extent) * n / (2*extent); then
        # align_corners=True normalization idx/(n-1)*2 - 1.
        idx = (p + self.bev_extent) * n / (2.0 * self.bev_extent)
        return idx / (n - 1) * 2.0 - 1.0

    def forward(self, instance_feature, trajs, memory, modal_num=1):
        """``instance_feature`` [B, M, C]; ``trajs`` [B*M, ts, 2] (deltas, in
        the planner's internal (lateral, forward) order); ``memory``
        [B, C, H, W]."""
        bs_modal, ts, _ = trajs.shape
        bs = bs_modal // modal_num
        c = memory.shape[1]

        trajs_cum = trajs.cumsum(dim=-2)
        key_points = self.kps_generator(trajs_cum.view(bs, modal_num, ts * 2))
        # [B, M, ts*5, 3] with (...,0)=lateral, (...,1)=forward

        weights = self.weights_fc(instance_feature.view(bs, modal_num, c))
        weights = weights.reshape(bs, modal_num, self.num_pts,
                                  self.num_groups).softmax(dim=-2)

        lat = key_points[..., 0]
        fwd = key_points[..., 1]
        if self.bev_axes == "forward_lateral":     # W <- forward, H <- lateral
            gx = self._norm(fwd, self.bev_w)
            gy = self._norm(lat, self.bev_h)
        else:                                      # W <- lateral, H <- forward
            gx = self._norm(lat, self.bev_w)
            gy = self._norm(fwd, self.bev_h)
        # grid_sample expects (x=W, y=H) last dim, batched over B*M
        grid = torch.stack([gx, gy], dim=-1)                      # [B,M,P,2]
        grid = grid.reshape(bs * modal_num, 1, self.num_pts, 2)

        mem = memory.repeat_interleave(modal_num, dim=0)          # [B*M,C,H,W]
        sampled = F.grid_sample(mem, grid, mode="bilinear",
                                padding_mode="zeros",
                                align_corners=True)               # [B*M,C,1,P]
        sampled = sampled.squeeze(2)                              # [B*M,C,P]
        # group-wise deformable aggregation: split C into G groups, each with
        # its own attention weights over the P sampled points (DAF layout).
        cg = c // self.num_groups
        sampled = sampled.view(bs * modal_num, self.num_groups, cg,
                               self.num_pts)
        w = weights.reshape(bs * modal_num, self.num_pts,
                            self.num_groups).permute(0, 2, 1)     # [B*M,G,P]
        pooled = (sampled * w[:, :, None, :]).sum(dim=-1)         # [B*M,G,cg]
        pooled = pooled.reshape(bs, modal_num, c)
        return self.output_proj(pooled) + instance_feature


class DiffusionPlanner(nn.Module):
    """Occ-token truncated-diffusion planner (DiffusionDrive nusc port)."""

    def __init__(self, plan_anchor_path=None, status_dim=9,
                 swap_axes=True, bev_axes="forward_lateral",
                 embed_dims=EMBED_DIMS, ego_fut_ts=EGO_FUT_TS,
                 ego_fut_mode=EGO_FUT_MODE, num_heads=NUM_HEADS,
                 dropout=DROPOUT, decouple_attn=DECOUPLE_ATTN,
                 device=None):
        super().__init__()
        self.embed_dims = embed_dims
        self.ego_fut_ts = ego_fut_ts
        self.ego_fut_mode = ego_fut_mode
        self.num_heads = num_heads
        self.decouple_attn = decouple_attn
        self.swap_axes = swap_axes

        # ---- occupancy-token scene encoder (adaptation) -------------------
        self.scene_proj = nn.Conv2d(BEV_C, embed_dims, kernel_size=1)
        self.scene_pos = nn.Parameter(
            torch.zeros(1, BEV_H * BEV_W, embed_dims))
        nn.init.normal_(self.scene_pos, std=0.02)
        self.agent_queries = nn.Embedding(NUM_DET, embed_dims)
        self.map_queries = nn.Embedding(NUM_MAP, embed_dims)
        self.agent_pool = CrossAttention(embed_dims, num_heads, dropout)
        self.map_pool = CrossAttention(embed_dims, num_heads, dropout)
        self.agent_anchor_embed = nn.Embedding(NUM_DET, embed_dims)
        self.map_anchor_embed = nn.Embedding(NUM_MAP, embed_dims)
        self.ego_token = nn.Parameter(torch.zeros(1, 1, embed_dims))
        nn.init.normal_(self.ego_token, std=0.02)
        self.ego_status_encoder = nn.Sequential(
            nn.Linear(status_dim, embed_dims), nn.ReLU(True))
        self.ego_anchor_embed = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1))

        # ---- interaction stack (plan-query refinement, adapted) -----------
        # reference order: [temp_gnn, gnn, norm, cross_gnn, norm, ffn, norm]*3
        # (single-frame: temp_gnn is dropped)
        self.interact_ops = [
            "gnn", "norm", "cross_gnn", "norm", "ffn", "norm"] * 3
        self.interact_layers = nn.ModuleList(
            [self._build_interact_op(op) for op in self.interact_ops])

        # ---- diffusion policy (faithful) ----------------------------------
        self.plan_anchor = nn.Parameter(
            self._load_plan_anchor(plan_anchor_path), requires_grad=False)
        self.plan_anchor_encoder = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1),
            nn.Linear(embed_dims, embed_dims))
        self.plan_pos_encoder = nn.Sequential(
            *linear_relu_ln(embed_dims, 1, 1, 768),
            nn.Linear(embed_dims, embed_dims))
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(embed_dims),
            nn.Linear(embed_dims, embed_dims * 4),
            nn.Mish(),
            nn.Linear(embed_dims * 4, embed_dims))

        self.diff_ops = [
            "traj_pooler", "self_attn", "norm", "agent_cross_gnn", "norm",
            "anchor_cross_gnn", "norm", "ffn", "norm", "modulation",
            "diff_refine"] * 2
        self.diff_layers = nn.ModuleList(
            [self._build_diff_op(op) for op in self.diff_ops])

        self.diffusion_scheduler = DDIMSchedulerLite(
            prediction_type="sample")

        self._init_weights()

    # ------------------------------------------------------------------
    def _build_interact_op(self, op):
        if op == "gnn":
            return GNN(self.embed_dims, self.num_heads, DROPOUT,
                       self.decouple_attn)
        if op == "cross_gnn":
            return CrossAttention(self.embed_dims, self.num_heads, DROPOUT)
        if op == "norm":
            return nn.LayerNorm(self.embed_dims)
        if op == "ffn":
            return AsymmetricFFN(self.embed_dims)
        raise ValueError(op)

    def _build_diff_op(self, op):
        if op == "traj_pooler":
            return BEVTrajPooler(self.embed_dims, self.ego_fut_ts)
        if op == "self_attn":
            return GNN(self.embed_dims, self.num_heads, DROPOUT,
                       decouple=False)
        if op == "agent_cross_gnn":
            return GNN(self.embed_dims, self.num_heads, DROPOUT,
                       self.decouple_attn)
        if op == "anchor_cross_gnn":
            return CrossAttention(self.embed_dims, self.num_heads, DROPOUT)
        if op == "norm":
            return nn.LayerNorm(self.embed_dims)
        if op == "ffn":
            return AsymmetricFFN(self.embed_dims)
        if op == "modulation":
            return V1ModulationLayer(self.embed_dims, if_global_cond=False,
                                     if_zeroinit_scale=False)
        if op == "diff_refine":
            return V4DiffMotionPlanningRefinementModule(
                self.embed_dims, self.ego_fut_ts, self.ego_fut_mode)
        raise ValueError(op)

    def _load_plan_anchor(self, path):
        if path and os.path.exists(path):
            anchor = np.load(path).astype(np.float32)
            assert anchor.shape == (CMD_MODES, self.ego_fut_mode,
                                    self.ego_fut_ts, 2), anchor.shape
            return torch.tensor(anchor, dtype=torch.float32)
        # Fallback (smoke tests only): a crude forward spread, internal
        # (lateral, forward) order.  Generate the real anchors with
        # scripts/kmeans_plan_anchors.py.
        ts = torch.arange(1, self.ego_fut_ts + 1, dtype=torch.float32)
        base = torch.stack([torch.zeros_like(ts), ts * 1.2], dim=-1)
        anchor = base[None, None].repeat(CMD_MODES, self.ego_fut_mode, 1, 1)
        lat = torch.linspace(-1.0, 1.0, self.ego_fut_mode)[:, None]
        anchor[..., 0] = anchor[..., 0] + lat
        return anchor.contiguous()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for op, layer in zip(self.diff_ops, self.diff_layers):
            if op not in ("diff_refine",) and hasattr(layer, "init_weight"):
                layer.init_weight()
        # reference: normal_(std=0.02) on time_mlp linear layers unless
        # if_init_timemlp=False (config uses False); keep xavier from above.

    # ------------------------------------------------------------------
    # normalization (internal (lateral, forward) order)
    # ------------------------------------------------------------------
    @staticmethod
    def normalize_ego_fut_trajs(trajs):
        x = (trajs[..., 0:1] / NORM_X_SCALE).clamp(-1, 1)
        y = (trajs[..., 1:2] + NORM_Y_OFFSET) / NORM_Y_SCALE
        y = (y.clamp(0, 1) * 2 - 1)
        return torch.cat([x, y], dim=-1)

    @staticmethod
    def denormalize_ego_fut_trajs(trajs):
        x = trajs[..., 0:1] * NORM_X_SCALE
        y = (trajs[..., 1:2] + 1) / 2 * NORM_Y_SCALE - NORM_Y_OFFSET
        return torch.cat([x, y], dim=-1)

    def _to_internal(self, trajs_fwd_lat):
        """(forward, lateral) -> (lateral, forward) if ``swap_axes``."""
        if not self.swap_axes:
            return trajs_fwd_lat
        return torch.stack([trajs_fwd_lat[..., 1], trajs_fwd_lat[..., 0]],
                           dim=-1)

    def _to_external(self, trajs_lat_fwd):
        if not self.swap_axes:
            return trajs_lat_fwd
        return torch.stack([trajs_lat_fwd[..., 1], trajs_lat_fwd[..., 0]],
                           dim=-1)

    # ------------------------------------------------------------------
    def _scene_tokens(self, latent):
        """[B,128,H,W] occupancy latent -> dense memory [B, HW, C]."""
        mem = self.scene_proj(latent)                       # [B,C,H,W]
        b, c, h, w = mem.shape
        tokens = mem.flatten(2).permute(0, 2, 1)            # [B,HW,C]
        tokens = tokens + self.scene_pos[:, :h * w]
        return tokens, mem

    def _interaction(self, memory, ego_status):
        """Agent/map/ego tokens + interaction stack -> per-token features and
        positional embeddings (the context for the diffusion branch)."""
        bs = memory.shape[0]
        agent = self.agent_queries.weight.unsqueeze(0).expand(bs, -1, -1)
        map_t = self.map_queries.weight.unsqueeze(0).expand(bs, -1, -1)
        agent = self.agent_pool(agent, memory, memory)
        map_t = self.map_pool(map_t, memory, memory)
        ego = self.ego_token.expand(bs, -1, -1)
        if ego_status is not None:
            ego = ego + self.ego_status_encoder(ego_status.float())[:, None]

        agent_embed = self.agent_anchor_embed.weight.unsqueeze(0).expand(
            bs, -1, -1)
        map_embed = self.map_anchor_embed.weight.unsqueeze(0).expand(
            bs, -1, -1)
        ego_embed = self.ego_anchor_embed(ego)              # [B,1,C]

        # [B, num_agent+1, C]
        tokens = torch.cat([agent, ego], dim=1)
        embed = torch.cat([agent_embed, ego_embed], dim=1)
        for op, layer in zip(self.interact_ops, self.interact_layers):
            if op == "gnn":
                tokens = layer(tokens, tokens, tokens,
                               query_pos=embed, key_pos=embed)
            elif op == "cross_gnn":
                tokens = layer(tokens, key=map_t, query_pos=embed,
                               key_pos=map_embed)
            elif op == "norm":
                tokens = layer(tokens)
            elif op == "ffn":
                tokens = layer(tokens)
        num_anchor = tokens.shape[1] - 1
        return tokens, embed, map_t, map_embed, num_anchor

    def _plan_query(self, ego_feature, ego_embed):
        """Reference plan-query construction (V13 lines 587-594 / 665-666)."""
        plan_anchor = self.plan_anchor.unsqueeze(0)          # [1,3,M,ts,2]
        plan_pos = gen_sineembed_for_position(plan_anchor[..., -1, :])
        plan_mode_query = self.plan_anchor_encoder(plan_pos).flatten(1, 2)
        plan_mode_query = plan_mode_query.unsqueeze(1)       # [B?,1,3*M,C]
        ego = (ego_feature + ego_embed)                      # [B,1,C]
        return plan_mode_query + ego.unsqueeze(2)            # [B,1,3*M,C]

    def _diffusion_stack(self, traj_feature, diff_plan_reg, memory,
                         plan_nav_query, ego_anchor_embed, time_embed):
        """Run ``diff_operation_order`` once; return (reg, cls).

        ``traj_feature`` [B,M,C]; ``diff_plan_reg`` [B*M,ts,2];
        ``memory`` [B,C,H,W]; ``plan_nav_query`` [B,M,C] (command selected);
        ``ego_anchor_embed`` [B,C]; ``time_embed`` [B,M,C]."""
        bs, modal = traj_feature.shape[:2]
        repeat_ego_embed = ego_anchor_embed.unsqueeze(1).expand(
            -1, modal, -1)
        agent_ctx = self._agent_ctx
        agent_embed = self._agent_embed
        plan_reg, plan_cls = None, None
        for op, layer in zip(self.diff_ops, self.diff_layers):
            if op == "traj_pooler":
                traj_feature = layer(traj_feature, diff_plan_reg, memory,
                                     modal_num=modal)
            elif op == "self_attn":
                traj_feature = layer(traj_feature, traj_feature, traj_feature)
            elif op == "agent_cross_gnn":
                traj_feature = layer(traj_feature, agent_ctx, agent_ctx,
                                     query_pos=repeat_ego_embed,
                                     key_pos=agent_embed)
            elif op == "anchor_cross_gnn":
                traj_feature = layer(traj_feature, key=plan_nav_query,
                                     value=plan_nav_query)
            elif op == "norm":
                traj_feature = layer(traj_feature)
            elif op == "ffn":
                traj_feature = layer(traj_feature)
            elif op == "modulation":
                traj_feature = layer(traj_feature, time_embed)
            elif op == "diff_refine":
                plan_reg, plan_cls = layer(traj_feature)
        return plan_reg, plan_cls

    def _set_agent_map_ctx(self, tokens, embed, num_anchor):
        """Cache the diffusion-branch cross-attention context.

        The reference uses ``instance_feature_selected`` (top-k det tokens) as
        agent context and includes the ego token; our :meth:`_interaction`
        returns ``[agent..., ego]`` so we expose the same split."""
        self._agent_ctx = tokens
        self._agent_embed = embed

    def _command_anchor(self, bs, device):
        idx = torch.arange(bs, device=device)
        return idx

    # ------------------------------------------------------------------
    def forward_train(self, latent, gt_deltas, command, ego_status=None,
                      gt_mask=None):
        """One training pass.

        ``latent`` [B,128,H,W]; ``gt_deltas`` [B,ts,2] per-step deltas in
        (forward, lateral); ``command`` [B,3] one-hot."""
        device = latent.device
        bs = latent.shape[0]
        memory, mem_feat = self._scene_tokens(latent)
        tokens, embed, _, _, num_anchor = self._interaction(memory, ego_status)
        self._set_agent_map_ctx(tokens, embed, num_anchor)
        ego_feature = tokens[:, num_anchor:]
        ego_embed = embed[:, num_anchor:]
        plan_query = self._plan_query(ego_feature, ego_embed)   # [B,1,18,C]

        cmd = command.argmax(dim=-1)
        bs_idx = torch.arange(bs, device=device)
        plan_anchor = self.plan_anchor.unsqueeze(0).expand(bs, -1, -1, -1, -1)
        cmd_plan_anchor = plan_anchor[bs_idx, cmd]              # [B,M,ts,2]
        zeros_cat = torch.zeros(bs, self.ego_fut_mode, 1, 2, device=device)
        cmd_plan_anchor = torch.cat([zeros_cat, cmd_plan_anchor], dim=2)
        tgt_cmd_plan_anchor = (cmd_plan_anchor[:, :, 1:, :]
                               - cmd_plan_anchor[:, :, :-1, :])  # [B,M,ts,2]

        odo_info_fut = self.normalize_ego_fut_trajs(tgt_cmd_plan_anchor)
        odo_info_fut = odo_info_fut.reshape(
            bs * self.ego_fut_mode, self.ego_fut_ts, 2)
        timesteps = torch.randint(0, TRUNC_TRAIN_T, (bs,), device=device)
        repeat_t = timesteps.repeat_interleave(self.ego_fut_mode)
        noise = torch.randn(odo_info_fut.shape, device=device)
        noisy = self.diffusion_scheduler.add_noise(
            original_samples=odo_info_fut, noise=noise, timesteps=repeat_t)
        noisy = torch.clamp(noisy, min=-1, max=1)
        diff_plan_reg = self.denormalize_ego_fut_trajs(noisy)   # [B*M,ts,2]

        traj_pos = gen_sineembed_for_position(diff_plan_reg, hidden_dim=128)
        traj_feature = self.plan_pos_encoder(traj_pos.flatten(-2))
        traj_feature = traj_feature.view(bs, self.ego_fut_mode, -1)
        time_embed = self.time_mlp(repeat_t).view(bs, self.ego_fut_mode, -1)

        plan_nav_query = plan_query.squeeze(1).view(
            bs, CMD_MODES, self.ego_fut_mode, -1)[bs_idx, cmd]  # [B,M,C]
        # the reference derives the command-selected plan query and anchor
        # independently of the interaction stack; ``tgt_cmd_plan_anchor`` above
        # is the normalized diffusion target.
        plan_reg, plan_cls = self._diffusion_stack(
            traj_feature, diff_plan_reg, mem_feat, plan_nav_query,
            ego_embed.squeeze(1), time_embed)

        return {
            "prediction": plan_reg,          # [B,1,3M,ts,2]
            "classification": plan_cls,      # [B,1,3M]
            "tgt_cmd_plan_anchor": tgt_cmd_plan_anchor,
            "gt": self._to_internal(gt_deltas.float()),
            "command": command,
            "gt_mask": gt_mask,
        }

    # ------------------------------------------------------------------
    @torch.no_grad()
    def plan(self, latent, ego_status=None, command=None):
        """Inference (reference ``forward_test`` truncated DDIM, 2 steps).

        Returns the command-selected cumulative plan ``[ts, 2]`` in
        (forward, lateral) order (numpy)."""
        self.eval()
        device = latent.device
        bs = latent.shape[0]
        memory, mem_feat = self._scene_tokens(latent)
        tokens, embed, _, _, num_anchor = self._interaction(memory, ego_status)
        self._set_agent_map_ctx(tokens, embed, num_anchor)
        ego_feature = tokens[:, num_anchor:]
        ego_embed = embed[:, num_anchor:]
        plan_query = self._plan_query(ego_feature, ego_embed)

        if command is None:
            command = torch.zeros(bs, CMD_MODES, device=device)
            command[:, -1] = 1.0
        cmd = command.argmax(dim=-1)
        bs_idx = torch.arange(bs, device=device)
        plan_anchor = self.plan_anchor.unsqueeze(0).expand(bs, -1, -1, -1, -1)
        cmd_plan_anchor = plan_anchor[bs_idx, cmd]
        zeros_cat = torch.zeros(bs, self.ego_fut_mode, 1, 2, device=device)
        cmd_plan_anchor = torch.cat([zeros_cat, cmd_plan_anchor], dim=2)
        tgt_cmd_plan_anchor = (cmd_plan_anchor[:, :, 1:, :]
                               - cmd_plan_anchor[:, :, :-1, :])

        plan_nav_query = plan_query.squeeze(1).view(
            bs, CMD_MODES, self.ego_fut_mode, -1)[bs_idx, cmd]

        self.diffusion_scheduler.set_timesteps(NUM_TRAIN_TIMESTEPS, device)
        roll_timesteps = (np.arange(0, DIFF_STEP_NUM) * DIFF_STEP_RATIO) \
            .round()[::-1].copy().astype(np.int64)
        roll_timesteps = torch.from_numpy(roll_timesteps).to(device)

        img = self.normalize_ego_fut_trajs(tgt_cmd_plan_anchor)
        noise = torch.randn(img.shape, device=device)
        trunc_t = torch.ones((bs,), device=device,
                             dtype=torch.long) * TRUNC_INIT_T
        img = self.diffusion_scheduler.add_noise(img, noise, trunc_t)
        img = img.view(bs * self.ego_fut_mode, self.ego_fut_ts, 2)

        plan_reg = plan_cls = None
        for k in roll_timesteps:
            x_boxes = torch.clamp(img, min=-1, max=1)
            diff_plan_reg = self.denormalize_ego_fut_trajs(x_boxes)
            traj_pos = gen_sineembed_for_position(diff_plan_reg,
                                                  hidden_dim=128)
            traj_feature = self.plan_pos_encoder(traj_pos.flatten(-2))
            traj_feature = traj_feature.view(bs, self.ego_fut_mode, -1)
            timesteps = torch.full((bs * self.ego_fut_mode,), int(k),
                                   device=device, dtype=torch.long)
            time_embed = self.time_mlp(timesteps).view(
                bs, self.ego_fut_mode, -1)
            plan_reg, plan_cls = self._diffusion_stack(
                traj_feature, diff_plan_reg, mem_feat, plan_nav_query,
                ego_embed.squeeze(1), time_embed)
            x_start = plan_reg
            if x_start.dim() != 3:
                x_start = x_start[:, :, -self.ego_fut_mode:, :].flatten(0, 2)
            x_start = self.normalize_ego_fut_trajs(x_start)
            img = self.diffusion_scheduler.step(
                model_output=x_start, timestep=int(k), sample=img)[0]

        if plan_reg.dim() != 3:
            plan_reg = plan_reg[:, :, -self.ego_fut_mode:, :].flatten(0, 2)
        # [B, M, ts, 2], command-selected (all 3 command groups are identical)
        plan_reg = plan_reg.view(bs, self.ego_fut_mode, self.ego_fut_ts, 2)
        plan_cls = plan_cls.reshape(bs, CMD_MODES, self.ego_fut_mode)
        cls_cmd = plan_cls[bs_idx, cmd]                         # [B,M]
        mode = cls_cmd.argmax(dim=-1)
        final = plan_reg[bs_idx, mode].cumsum(dim=-2)           # [B,ts,2]
        out = self._to_external(final)                          # (fwd, lat)
        return out.squeeze(0).cpu().numpy()

    # ------------------------------------------------------------------
    def loss(self, out, gt_deltas, command, gt_mask=None,
             cls_weight=0.5, reg_weight=1.0):
        """Planning losses (softmax focal over modes + L1 on the best mode).

        The reference uses mmdet ``FocalLoss`` (sigmoid) over the command
        branch and ``V1PlanningTarget`` best-mode assignment; we implement the
        mutually-exclusive softmax focal equivalent and the same best-mode
        selection (closest cumulative trajectory to the GT)."""
        device = gt_deltas.device
        bs = gt_deltas.shape[0]
        pred = out["prediction"]                                # [B,1,3M,ts,2]
        cls = out["classification"]                             # [B,1,3M]
        anchor = out["tgt_cmd_plan_anchor"]                     # [B,M,ts,2]
        gt_int = self._to_internal(gt_deltas.float())           # [B,ts,2]

        pred = pred.reshape(bs, CMD_MODES, 1, self.ego_fut_mode,
                            self.ego_fut_ts, 2)
        cls = cls.reshape(bs, CMD_MODES, 1, self.ego_fut_mode)
        cmd = command.argmax(dim=-1)
        bs_idx = torch.arange(bs, device=device)
        pred_cmd = pred[bs_idx, cmd].squeeze(1)                 # [B,M,ts,2]
        cls_cmd = cls[bs_idx, cmd].squeeze(1)                   # [B,M]

        # best mode = anchor closest (cumulative, masked) to the GT
        gt_cum = gt_int.cumsum(dim=-2)
        anchor_cum = anchor.cumsum(dim=-2)                      # [B,M,ts,2]
        dist = (anchor_cum - gt_cum[:, None]).norm(dim=-1)      # [B,M,ts]
        if gt_mask is not None:
            dist = dist * gt_mask[:, None].float()
        mode_idx = dist.mean(dim=-1).argmin(dim=-1)             # [B]
        best = pred_cmd[bs_idx, mode_idx]                       # [B,ts,2]

        mask = (gt_mask.float()[:, :, None] if gt_mask is not None
                else torch.ones_like(gt_int[..., :1]))
        reg_loss = (F.l1_loss(best, gt_int, reduction="none") * mask).mean()

        cls_target = F.one_hot(mode_idx, self.ego_fut_mode).float()
        logp = F.log_softmax(cls_cmd, dim=-1)
        focal = -((1 - logp.exp()) ** 2.0) * logp * cls_target
        alpha = 0.25 * cls_target + 0.75 * (1 - cls_target)
        cls_loss = (alpha * focal).sum(dim=-1).mean()

        total = cls_weight * cls_loss + reg_weight * reg_loss
        return {"loss": total, "cls_loss": cls_loss.detach(),
                "reg_loss": reg_loss.detach()}


# --------------------------------------------------------------------------
# Closed-loop wrapper (mirrors worldocc/planners/bev_planner.py)
# --------------------------------------------------------------------------
class DiffusionPlannerClosedLoop:
    """Closed-loop wrapper: occ-token history -> plan (env frame, x fwd/y left).

    ``bev_history`` [T,128,50,50] (oldest..current); ``lcf`` [9] ego status;
    ``command`` [3] one-hot (RIGHT, LEFT, FORWARD).  This port is single-frame
    (current token only); temporal conditioning is a TODO."""

    def __init__(self, ckpt="", device="cuda:0", plan_anchor_path=None):
        self.device = device
        self.model = DiffusionPlanner(
            plan_anchor_path=plan_anchor_path).to(device)
        if ckpt and os.path.exists(ckpt):
            state = torch.load(ckpt, map_location="cpu")
            self.model.load_state_dict(state.get("state_dict", state))
        self.model.eval()

    def plan(self, bev_history, lcf, command):
        bh = np.asarray(bev_history)
        x = torch.from_numpy(bh[-1]).float().to(self.device).unsqueeze(0)
        st = torch.from_numpy(np.asarray(lcf, np.float32)).to(
            self.device).unsqueeze(0)
        cmd = torch.from_numpy(np.asarray(command, np.float32)).to(
            self.device).unsqueeze(0)
        with torch.no_grad():
            return self.model.plan(x, ego_status=st, command=cmd)


def load_token_plan_anchor(path=None):
    """Convenience loader used by the training/eval scripts."""
    if path is None:
        path = os.path.join("data", "kmeans",
                            f"kmeans_plan_{EGO_FUT_MODE}.npy")
    return path


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = DiffusionPlanner().to(dev)
    latent = torch.randn(2, BEV_C, BEV_H, BEV_W, device=dev)
    gt = torch.randn(2, EGO_FUT_TS, 2, device=dev) * 0.5
    gt[..., 0] = gt[..., 0].abs() + 0.5        # forward
    cmd = torch.zeros(2, CMD_MODES, device=dev)
    cmd[:, -1] = 1.0
    st = torch.randn(2, 9, device=dev)
    out = model.forward_train(latent, gt, cmd, ego_status=st)
    print("prediction", tuple(out["prediction"].shape))
    print("classification", tuple(out["classification"].shape))
    losses = model.loss(out, gt, cmd)
    print({k: float(v) for k, v in losses.items()})
    plan = model.plan(latent, ego_status=st, command=cmd)
    print("plan", plan.shape, plan)
