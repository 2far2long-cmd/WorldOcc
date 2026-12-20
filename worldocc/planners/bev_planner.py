"""Faithful occupancy-world port of BEV-Planner ("Is Ego Status All You Need?"),
trained on the PRE-COMPUTED occupancy scene-tokenizer latents.

  latent (128x50x50, from data/nuscenes/save_dir/token_4f/) -> Linear proj
    -> [256, 50, 50] BEV
  ego query (learnable) --MLN(command)--> cross-attn over the latent tokens
    -> per-mode trajectory MLP -> [B, 3, 6, 2] per-step displacements

The frozen ii_scene_tokenizer's Encoder2D+VQ is the occupancy BEV encoder (a
single-scale, learned compression of the occ; no multi-scale FPN is needed).
The planner head (ego query, MLN, cross-attention, per-mode decoder) and the
three ego-representation variants are faithful to the original; the original
never paints the ego (``with_ego_as_agent=False``).

Variants:
  * ``no_ego``      -- no ego status anywhere;
  * ``ego_in_bev``  -- ego status added to the latent BEV (can_bus path);
  * ``ego_in_plan`` -- ego status concatenated to the refined ego query.

Output convention: per-step ego displacements (x=forward, y=left), one per
command mode; the command selects the mode (the official NaivePlannerHead).
"""
import numpy as np
import torch
import torch.nn as nn

BEV_C, BEV_H, BEV_W = 128, 50, 50     # frozen tokenizer latent size
EGO_STATUS_DIM = 9
COMMAND_DIM = 3
FUT_STEPS = 6
EGO_FUT_MODE = 3
# Single-frame variants.  ``ego_in_bev`` / ``ego_in_bev_plan`` are the
# history-dropped (sf) counterparts of the temporal ``plus`` / ``plusplus``:
# sf of ``+``  = ego-in-BEV only; sf of ``++`` = ego-in-BEV AND ego-in-Plan.
# ``no_ego`` / ``ego_in_plan`` (ego-in-Plan only) are kept only for legacy /
# per-route ablations, NOT as report rows.
VARIANTS = ('no_ego', 'ego_in_bev', 'ego_in_plan', 'ego_in_bev_plan')

# Ego-only baselines (report / fair rows): ALL baselines take the ego status as
# input; the history-dropped (sf) rows are the exact ``+`` / ``++`` heads minus
# the temporal frames.  Baselines WITHOUT ego state are not trained/evaluated.
EGO_VARIANTS = ('ego_in_bev', 'ego_in_bev_plan')
TEMPORAL_EGO_VARIANTS = ('plus', 'plusplus')


@torch.no_grad()
def encode_occ(tokenizer, occ, device='cuda:0'):
    """Encode a raw occ [B, 200, 200, 16] (or [200,200,16]) with the frozen
    tokenizer -> [B, 128, 50, 50] latent (start of sequence, identity motion)."""
    occ = torch.as_tensor(np.asarray(occ)).long()
    if occ.dim() == 3:
        occ = occ.unsqueeze(0)
    occ = occ.to(device)
    z, shapes = tokenizer.forward_encoder(occ.unsqueeze(1))
    B = z.shape[0]
    meta = [{'start_of_sequence': True,
             'curr_to_prev_ego_rt': np.eye(4, dtype=np.float32),
             'bda_mat': torch.eye(4, device=device)} for _ in range(B)]
    sampled = tokenizer.align_bev(z, meta)
    z_q, _, _ = tokenizer.vq(z, sampled)
    return z_q


class MLN(nn.Module):
    """Modulated LayerNorm (the original ``MLN``): FiLM-gamma/beta on the
    command code, applied to the ego query."""

    def __init__(self, c_dim, f_dim=256):
        super().__init__()
        self.reduce = nn.Sequential(nn.Linear(c_dim, f_dim), nn.ReLU(True))
        self.gamma = nn.Linear(f_dim, f_dim)
        self.beta = nn.Linear(f_dim, f_dim)
        self.ln = nn.LayerNorm(f_dim, elementwise_affine=False)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x, c):
        x = self.ln(x)
        c = self.reduce(c)
        return self.gamma(c) * x + self.beta(c)


def build_deform_attn(embed_dims, num_heads, num_points):
    """Single-scale, ego-anchored deformable cross-attention (BEVFormer-style
    MSDeformAttn) used by the Deform-BEV-Planner variants.

    Drop-in for the ``nn.MultiheadAttention`` ego cross-attention of the
    faithful BEV-Planner: a single 50x50 level, 8 heads x ``num_points``
    sampling points, queried around the ego reference (the BEV centre).  The
    module already applies ``dropout(output) + identity`` (its residual), so
    the planner's ``norm1 -> FFN -> norm2`` tail is left untouched.  Imported
    lazily because the mmdet3d ii_former extension is only required on CUDA."""
    from mmdet3d.models.worldocc.world_model.ii_former.self_attention import \
        SelfAttention
    return SelfAttention(embed_dims=embed_dims, num_heads=num_heads,
                         num_levels=1, num_points=num_points, dropout=0.1,
                         batch_first=True)


def deform_ego_cross_attn(attn, q, ctx):
    """Ego-query deformable cross-attention over the 50x50 latent.

    The mmcv ``ms_deform_attn`` CUDA op requires its batch (the number of
    queries = ``bs`` here) to be ``<= im2col_step`` (64) or a multiple of it,
    which partial validation batches (e.g. 127 samples) would otherwise break.
    Pad the batch up to a multiple of 64, attend, then trim back to ``bs``.
    ``attn`` is the mmdet3d ``SelfAttention`` (already residual ``+ identity``,
    dropout=0.1); ``q`` [B, 1, C]; ``ctx`` [B, HW, C]."""
    B = q.shape[0]
    pad = 0
    if B > 64 and B % 64 != 0:
        pad = (-B) % 64
        q = torch.cat([q, q[:pad]], dim=0)
        ctx = torch.cat([ctx, ctx[:pad]], dim=0)
    spatial_shapes = q.new_tensor([[BEV_H, BEV_W]], dtype=torch.long)
    level_start_index = q.new_zeros(1, dtype=torch.long)
    ref_pts = q.new_full((q.shape[0], 1, 1, 2), 0.5)   # ego = BEV centre
    out = attn(q, value=ctx, reference_points=ref_pts,
               spatial_shapes=spatial_shapes,
               level_start_index=level_start_index)
    if pad:
        out = out[:B]
    return out


class BEVPlanner(nn.Module):
    """The whole BEV-Planner model (tokenizer latent + planner head) with the
    three ego-representation variants.

    ``latent`` [B, 128, 50, 50]: the pre-computed frozen-tokenizer latent of
    the current occupancy frame.  ``ego_status`` [B, 9]: the GT ego lcf
    feature.  ``command`` [B, 3]: one-hot (RIGHT, LEFT, FORWARD).
    Returns per-step ego displacements [B, 3, 6, 2].
    """

    def __init__(self, variant, embed_dims=BEV_C, num_heads=8, attn='cross',
                 num_points=4):
        super().__init__()
        assert variant in VARIANTS
        assert embed_dims == BEV_C      # respect the tokenizer's embed dim
        assert attn in ('cross', 'deform')
        self.variant = variant
        self.embed_dims = embed_dims
        self.attn = attn

        self.query_embedding = nn.Embedding(1, embed_dims)   # the ego query Q
        self.mln = MLN(COMMAND_DIM, embed_dims)

        # ego_img_decoder: one cross-attention layer + FFN (faithful to the
        # original CustomTransformerDecoder 'cross_attn, norm, ffn, norm' order).
        # ``attn='deform'`` swaps the global cross-attention (one query over
        # all HW latent tokens) for a single-level ego-anchored deformable
        # attention (the "Deform-BEV-Planner" ablation); everything else
        # (MLN / FFN / norms / per-mode decoder) is unchanged.
        if attn == 'cross':
            self.cross_attn = nn.MultiheadAttention(
                embed_dims, num_heads, dropout=0.1, batch_first=True)
        else:
            self.deform_attn = build_deform_attn(embed_dims, num_heads,
                                                 num_points)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, 1024), nn.ReLU(True), nn.Dropout(0.1),
            nn.Linear(1024, embed_dims), nn.Dropout(0.1))
        self.norm2 = nn.LayerNorm(embed_dims)

        if variant in ('ego_in_bev', 'ego_in_bev_plan'):
            self.can_bus_mlp = nn.Sequential(
                nn.Linear(EGO_STATUS_DIM, embed_dims), nn.ReLU(True))
        dec_in = embed_dims + (EGO_STATUS_DIM if variant in
                               ('ego_in_plan', 'ego_in_bev_plan') else 0)
        self.ego_fut_decoder = nn.Sequential(
            nn.Linear(dec_in, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, EGO_FUT_MODE * FUT_STEPS * 2))

    def forward(self, latent, ego_status=None, command=None):
        traj = self.ego_fut_decoder(self._encode_q(latent, ego_status,
                                                   command)).view(
            latent.shape[0], EGO_FUT_MODE, FUT_STEPS, 2)     # per-step deltas
        return traj

    def _encode_q(self, latent, ego_status=None, command=None):
        """Everything before the trajectory decoder -> the refined ego query
        ``q`` [B, embed_dims (+ EGO_STATUS_DIM for ``ego_in_plan`` /
        ``ego_in_bev_plan``)].  Shared by ``forward`` and the headless
        ``forward_q`` used by the from-scratch-SB3-heads post-training."""
        B = latent.shape[0]
        bev = latent                                         # [B,128,50,50]
        if self.variant in ('ego_in_bev', 'ego_in_bev_plan'):
            assert ego_status is not None
            bev = bev + self.can_bus_mlp(ego_status)[:, :, None, None]
        ctx = bev.flatten(2).permute(0, 2, 1)                # [B, HW, C]

        q = self.query_embedding.weight.unsqueeze(0).expand(B, -1, -1)
        assert command is not None
        # MLN operates on the 2-D [B, C] query, then the batch dim is restored
        # (faithful to the original ``ego_query.unsqueeze(1)`` order).
        q = self.mln(q.squeeze(1), command.float()).unsqueeze(1)
        if self.attn == 'deform':
            q = deform_ego_cross_attn(self.deform_attn, q, ctx)
        else:
            q = q + self.cross_attn(q, ctx, ctx)[0]     # cross-attn (res)
        q = self.norm1(q)
        q = q + self.ffn(q)                                  # FFN (res)
        q = self.norm2(q).squeeze(1)                         # [B, C]

        if self.variant in ('ego_in_plan', 'ego_in_bev_plan'):
            assert ego_status is not None
            q = torch.cat([q, ego_status.float()], dim=-1)
        return q

    def forward_q(self, latent, ego_status=None, command=None):
        """Headless forward: the refined ego query only, no 3-way plan (used
        when the BC 3-way ``ego_fut_decoder`` is discarded for the SB3-heads
        post-training)."""
        return self._encode_q(latent, ego_status, command)


def plan_from_pred(pred, command):
    """Pred per-step deltas [B, 3, 6, 2] + one-hot command [B, 3] ->
    the command-selected cumulative trajectory [B, 6, 2] (x forward, y left)."""
    idx = torch.argmax(command, dim=-1)
    sel = pred[torch.arange(pred.shape[0]), idx]             # [B,6,2] deltas
    return torch.cumsum(sel, dim=1)


# ── Temporal variants (the 4 official BEV-Planner rows) ─────────────────────
TEMPORAL_VARIANTS = ('star', 'plain', 'plus', 'plusplus')


class TemporalFusion(nn.Module):
    """Exact port of the original BEV-Planner temporal fusion.

    Each of the ``T`` keyframes (current + history, age = j*0.5 s) gets its
    temporal-offset channel appended, is projected by a shared 1x1 time-conv
    (BN+ReLU), then the ``T`` frames are concatenated and fused by a 1x1
    cat-conv (BN+ReLU), mirroring ``history_keyframe_time_conv`` +
    ``history_keyframe_cat_conv``."""

    def __init__(self, c=BEV_C, t=5, out_c=BEV_C):
        super().__init__()
        self.time_conv = nn.Sequential(
            nn.Conv2d(c + 1, c, 1), nn.BatchNorm2d(c), nn.ReLU(True))
        self.cat_conv = nn.Sequential(
            nn.Conv2d(c * t, out_c, 1), nn.BatchNorm2d(out_c),
            nn.ReLU(True))

    def forward(self, latents):
        B, T, C, H, W = latents.shape
        ages = (torch.arange(T, device=latents.device).float() * 0.5)
        keyframes = []
        for j in range(T):
            f = latents[:, j]                                  # [B,C,H,W]
            off = ages[j].view(1, 1, 1, 1).expand(B, 1, H, W)
            keyframes.append(self.time_conv(torch.cat([f, off], 1)))
        return self.cat_conv(torch.cat(keyframes, 1))          # [B,out_c,H,W]


class BEVPlannerTemporal(nn.Module):
    """The 4 official BEV-Planner variants (ID-9..12) on the tokenizer latent.

      star     -- single frame, no ego status (ID-9, == ``no_ego``);
      plain    -- history (current + 4 past, fused), no ego status (ID-10);
      plus     -- history + ego status added to the fused BEV (ID-11);
      plusplus -- history + ego-in-BEV + ego-in-plan (ID-12).

    ``star`` shares the planner architecture with ``BEVPlanner('no_ego')`` so
    its checkpoint can be loaded unchanged.  ``latents`` [B, T, 128, 50, 50]
    with frame 0 = current.
    """

    def __init__(self, variant, embed_dims=BEV_C, num_heads=8, t=5,
                 attn='cross', num_points=4):
        super().__init__()
        assert variant in TEMPORAL_VARIANTS
        assert embed_dims == BEV_C
        assert attn in ('cross', 'deform')
        self.variant = variant
        self.embed_dims = embed_dims
        self.attn = attn

        if variant != 'star':
            self.fusion = TemporalFusion(c=BEV_C, t=t, out_c=BEV_C)

        # planner head (identical layout to BEVPlanner, so ``star`` loads the
        # ``no_ego`` checkpoint).  ``attn='deform'`` swaps the global
        # cross-attention for the single-scale ego-anchored deformable one
        # (the Deform-BEV-Planner ablation), keeping the rest of the head.
        self.query_embedding = nn.Embedding(1, embed_dims)
        self.mln = MLN(COMMAND_DIM, embed_dims)
        if attn == 'cross':
            self.cross_attn = nn.MultiheadAttention(
                embed_dims, num_heads, dropout=0.1, batch_first=True)
        else:
            self.deform_attn = build_deform_attn(embed_dims, num_heads,
                                                 num_points)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, 1024), nn.ReLU(True), nn.Dropout(0.1),
            nn.Linear(1024, embed_dims), nn.Dropout(0.1))
        self.norm2 = nn.LayerNorm(embed_dims)

        if variant in ('plus', 'plusplus'):
            self.can_bus_mlp = nn.Sequential(
                nn.Linear(EGO_STATUS_DIM, embed_dims), nn.ReLU(True))
        dec_in = embed_dims + (EGO_STATUS_DIM if variant == 'plusplus'
                               else 0)
        self.ego_fut_decoder = nn.Sequential(
            nn.Linear(dec_in, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, embed_dims), nn.ReLU(True),
            nn.Linear(embed_dims, EGO_FUT_MODE * FUT_STEPS * 2))

    def _encode_q(self, latents, ego_status=None, command=None):
        """Everything before the trajectory decoder -> the refined ego query.

        ``q`` [B, embed_dims (+ EGO_STATUS_DIM for ``plusplus``)] is the
        scene-aggregated ego query (after the MLN, cross-attention and FFN,
        plus the ego-status concat for ``plusplus``) --- the feature used by
        the RL value head.  Shared by ``forward_parts`` and the headless
        ``forward_q`` used by the from-scratch-SB3-heads post-training."""
        B = latents.shape[0]
        if self.variant == 'star':
            bev = latents[:, 0]                              # [B,128,50,50]
        else:
            bev = self.fusion(latents)                       # [B,128,50,50]
        if self.variant in ('plus', 'plusplus'):
            assert ego_status is not None
            bev = bev + self.can_bus_mlp(ego_status)[:, :, None, None]
        ctx = bev.flatten(2).permute(0, 2, 1)                # [B, HW, C]

        q = self.query_embedding.weight.unsqueeze(0).expand(B, -1, -1)
        assert command is not None
        q = self.mln(q.squeeze(1), command.float()).unsqueeze(1)
        if self.attn == 'deform':
            q = deform_ego_cross_attn(self.deform_attn, q, ctx)
        else:
            q = q + self.cross_attn(q, ctx, ctx)[0]
        q = self.norm1(q)
        q = q + self.ffn(q)
        q = self.norm2(q).squeeze(1)

        if self.variant == 'plusplus':
            assert ego_status is not None
            q = torch.cat([q, ego_status.float()], dim=-1)
        return q

    def forward_q(self, latents, ego_status=None, command=None):
        """Headless forward: the refined ego query only, no 3-way plan.

        Used when the BC 3-way ``ego_fut_decoder`` is discarded and the
        planner is post-trained with SB3's own (default-init) pi/vf heads on
        top of the pretrained query encoder."""
        return self._encode_q(latents, ego_status, command)

    def forward_parts(self, latents, ego_status=None, command=None):
        """One backbone pass returning the refined ego query and the plan.

        ``q`` [B, embed_dims] is the scene-aggregated ego query (after the
        MLN, cross-attention and FFN, before the trajectory decoder) --- the
        RL value feature; ``traj`` [B, 3, 6, 2] are the per-mode per-step
        displacement deltas (the RL action mean, command-selected)."""
        B = latents.shape[0]
        q = self._encode_q(latents, ego_status, command)
        traj = self.ego_fut_decoder(q).view(
            B, EGO_FUT_MODE, FUT_STEPS, 2)
        return q, traj

    def forward(self, latents, ego_status=None, command=None):
        _, traj = self.forward_parts(latents, ego_status, command)
        return traj


class BevPlannerClosedLoop:
    """Closed-loop wrapper: token history -> plan (env frame, x forward/left).

    ``bev_history`` [5,128,50,50] (oldest..current) from the env obs;
    ``lcf`` [9] the ego lcf status; ``command`` [3] one-hot (RIGHT, LEFT,
    FORWARD).  For the single-frame variants the current token is used;
    the temporal variants reverse the history so frame 0 = current.
    """

    def __init__(self, variant, ckpt='', device='cuda:0', attn='cross'):
        self.variant = variant
        self.device = device
        deform = attn == 'deform'
        if variant in ('plain', 'plus', 'plusplus', 'star'):
            self.model = BEVPlannerTemporal(variant, attn=attn)
            src = 'no_ego' if variant == 'star' else variant
        else:
            self.model = BEVPlanner(variant, attn=attn)
            src = variant
        if deform:
            path = ckpt or f'ckpts/deform_bev_planner/deform_bev_planner_' \
                f'{src}.pt'
        else:
            path = ckpt or f'ckpts/bev_planner/bev_planner_{src}.pt'
        self.model.load_state_dict(torch.load(path)['state_dict'])
        self.model.to(device).eval()

    def plan(self, bev_history, lcf, command):
        bh = np.asarray(bev_history)
        if self.variant in ('plain', 'plus', 'plusplus', 'star'):
            lats = bh[::-1].copy()                       # [current, past1..4]
            x = torch.from_numpy(lats).float().to(self.device).unsqueeze(0)
        else:
            x = torch.from_numpy(bh[-1]).float().to(self.device).unsqueeze(0)
        st = torch.from_numpy(np.asarray(lcf, np.float32)).to(self.device) \
            .unsqueeze(0)
        cmd = torch.from_numpy(np.asarray(command, np.float32)).to(self.device) \
            .unsqueeze(0)
        with torch.no_grad():
            pred = self.model(x, ego_status=st, command=cmd)
        return plan_from_pred(pred, cmd).squeeze(0).cpu().numpy()


class BevQPlannerClosedLoop:
    """Closed-loop plan from an ``--sb3-heads`` post-trained snapshot.

    Reproduces the deterministic plan of the SB3-heads variant
    (``BevQPolicy`` in ``worldocc/trainer/bev_planner_ppo.py``): the BC 3-way
    ``ego_fut_decoder`` is gone, the query-q feature is produced by the
    headless pretrained encoder (``forward_q``) and SB3's stock ``pi`` MLP +
    ``action_net`` (default init, trained by PPO) emit the single 6x2 plan
    deltas, cumsummed into the 6-waypoint plan the env executes.

    ``ckpt`` is a trainer snapshot dict ``{backbone, mlp_extractor,
    action_net, ...}`` (the ``.final.pt`` of ``scripts/train_bev_planner_ppo.py
    --sb3-heads``).  ``bev_history`` [5,128,50,50] oldest..current,
    ``lcf`` [9] and one-hot ``command`` [3] follow the BEV-Planner closed-loop
    convention.
    """

    def __init__(self, ckpt='', variant='plusplus', device='cuda:0'):
        self.variant = variant
        self.device = device
        path = ckpt or f'ckpts/bev_ppo/sb3_heads.final.pt'
        snap = torch.load(path, map_location='cpu')

        if variant in ('star', 'plain', 'plus', 'plusplus'):
            self.backbone = BEVPlannerTemporal(variant)
            self.temporal = True
        else:
            self.backbone = BEVPlanner(variant)
            self.temporal = False
        del self.backbone.ego_fut_decoder        # discard the 3-way head
        self.backbone.load_state_dict(snap['backbone'])
        self.backbone.to(device).eval()

        # Rebuild SB3's stock pi MLP from the snapshot (pi=[..] linear layers
        # at even indices 0/2/.. with a ReLU after each, matching SB3's
        # ``create_mlp``), then the action head -> the 12-dim delta mean.
        mkeys = snap['mlp_extractor']
        layers = []
        idx = 0
        while f'policy_net.{idx}.weight' in mkeys:
            w = mkeys[f'policy_net.{idx}.weight']
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data.copy_(w)
            lin.bias.data.copy_(mkeys[f'policy_net.{idx}.bias'])
            layers += [lin, nn.ReLU(True)]
            idx += 2
        self.pi_net = nn.Sequential(*layers).to(device).eval()
        w = snap['action_net']['weight']
        self.action_net = nn.Linear(w.shape[1], w.shape[0])
        self.action_net.weight.data.copy_(w)
        self.action_net.bias.data.copy_(snap['action_net']['bias'])
        self.action_net.to(device).eval()

    def plan(self, bev_history, lcf, command):
        bh = np.asarray(bev_history)
        st = torch.from_numpy(np.asarray(lcf, np.float32)).to(self.device) \
            .unsqueeze(0)
        cmd = torch.from_numpy(np.asarray(command, np.float32)).to(self.device) \
            .unsqueeze(0)
        if self.temporal:
            # temporal variants need the history, current-first
            x = torch.from_numpy(bh[::-1].copy()).float().to(self.device) \
                .unsqueeze(0)                       # [1,5,128,50,50]
        else:
            # single-frame variants consume only the CURRENT latent (last of
            # the oldest..current history, like BevPlannerClosedLoop).
            x = torch.from_numpy(bh[-1]).float().to(self.device) \
                .unsqueeze(0)                       # [1,128,50,50]
        with torch.no_grad():
            q = self.backbone.forward_q(x, ego_status=st, command=cmd)
            deltas = self.action_net(self.pi_net(q))     # [1,12] mean
        return np.cumsum(deltas.squeeze(0).cpu().numpy().reshape(6, 2),
                         axis=0).astype(np.float32)
