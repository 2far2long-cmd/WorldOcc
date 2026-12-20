"""Faithful occupancy port of WorldEngine/AlgEngine's ``TrajScoringHead``.

Reproduces the WE planner head on the occupancy modality; only what MUST change
for our simulator/protocol is adapted (plan = 6 waypoints @2 Hz over 3 s, frozen
occupancy tokenizer as the perception encoder, xy-only GT plans).

Structure (mirrors ``traj_scoring_head.py``):
    occupancy latent history [B,5,128,50,50]  (frozen tokenizer)
      -> TemporalFusion -> fused BEV  [B,128,50,50]
    L k-means candidate ego plans (frozen vocab buffer)   [L,6,2]
      candidate embedding pos_embed(flattened plan) + status_embed(lcf9, cmd)
    per-candidate WE decoder: candidate queries sample the fused BEV along
      their OWN future waypoints (deformable trajectory sampling, num_steps=6)
      and cross-attend those step features (num_steps keys), then ffn+norm
      (op order cross -> norm -> ffn -> norm)
    per-candidate imi MLP -> 1 logit; softmax over L; plan = vocab[argmax]

Sampling coordinates: ego-centred plan frame x = forward, y = left (m); the OCC
BEV grid is 50x50 over +/-40 m with row index = x, column index = y
(``actor_editing.meters_to_pixel``), so grid_sample coords = (y, x) / 40.
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from worldocc.planners.bev_planner import TemporalFusion, BEV_C

FUT = 6          # waypoints per candidate (== our plan horizon @ 2 Hz)
C = BEV_C        # 128 (frozen-tokenizer latent channel dim)
RANGE_M = 40.0   # BEV half-range (m) of the 50x50 occupancy latent


def _load_vocab(vocab):
    if isinstance(vocab, str):
        vocab = np.load(vocab)
    return torch.as_tensor(np.asarray(vocab, np.float32))


class VocabTrajScoringHead(nn.Module):
    """WE-style vocab trajectory scorer on occupancy (IL base head)."""

    def __init__(self, vocab, d_ffn=256, num_heads=8):
        super().__init__()
        v = _load_vocab(vocab)
        assert v.ndim == 3 and v.shape[1:] == (FUT, 2), v.shape
        self.L = int(v.shape[0])
        self.register_buffer('vocab', v, persistent=False)   # frozen vocab
        self.n_heads = num_heads

        # occupancy temporal fusion (trainable; tokenizer frozen)
        self.fusion = TemporalFusion(c=C, t=5, out_c=C)

        # candidate embedding + ego-status embedding (WE pos_embed/status_embed)
        self.pos_embed = nn.Sequential(
            nn.Linear(FUT * 2, C), nn.ReLU(True),
            nn.Linear(C, C), nn.ReLU(True))
        self.status_embed = nn.Sequential(
            nn.Linear(9 + 3, C), nn.ReLU(True), nn.Linear(C, C))  # lcf9+cmd

        # WE decoder blocks (cross-attn -> norm -> ffn -> norm, residuals).
        # Cross-attn = trajectory sampling over the fused BEV (implemented in
        # ``_decode``); the norms/ffn are the per-block learned parts.
        self.dec_norm = nn.LayerNorm(C)
        self.ffn = nn.Sequential(nn.Linear(C, d_ffn), nn.ReLU(True),
                                 nn.Linear(d_ffn, C))

        # per-candidate scoring head (WE ``imi``: MLP -> 1 logit)
        self.imi_head = nn.Sequential(
            nn.Linear(C, d_ffn), nn.ReLU(True),
            nn.Linear(d_ffn, d_ffn), nn.ReLU(True),
            nn.Linear(d_ffn, 1))

    # ── fused occupancy BEV ───────────────────────────────────────────────
    def fused_bev(self, bev_history):
        """bev_history [B,5,C,50,50] current-first -> fused [B,C,50,50]."""
        return self.fusion(bev_history)

    # ── per-candidate trajectory sampling on the OCC BEV grid ─────────────
    def _sample(self, bev, cand_pts):
        """bilinear sample ``bev`` [B,C,H,W] at candidate waypoints.

        cand_pts [L,6,2] (x fwd, y left, m) -> path [B,L,6,C]."""
        # grid_sample coords: [...,0] = col = y, [...,1] = row = x
        coords = torch.stack([cand_pts[..., 1], cand_pts[..., 0]], dim=-1)
        coords = (coords / RANGE_M).clamp(-1.0, 1.0)          # [L,6,2]
        B = bev.shape[0]
        grid = coords.unsqueeze(0).expand(B, -1, -1, -1)      # [B,L,6,2]
        grid = grid.reshape(B, self.L * FUT, 1, 2)
        feat = F.grid_sample(bev, grid, align_corners=False)  # [B,C,L*6,1]
        feat = feat.reshape(B, C, self.L, FUT).permute(0, 2, 3, 1)  # [B,L,6,C]
        return feat

    def candidate_queries(self, batch, device, ego_status, command):
        """[B, L, C] = pos_embed(vocab) + status_embed(lcf9, cmd)."""
        flat = self.vocab.reshape(self.L, -1)                 # [L,12]
        pe = self.pos_embed(flat)                             # [L,C]
        st = self.status_embed(torch.cat(
            [ego_status.float(), command.float()], dim=-1))   # [B,C]
        return pe.unsqueeze(0) + st.unsqueeze(1)              # [B,L,C]

    def _decode(self, cand, bev):
        """WE op order cross->norm->ffn->norm: candidates sample their own
        future corridor on the BEV and cross-attend those step features."""
        path = self._sample(bev, self.vocab)                  # [B,L,6,C]
        q = self.dec_norm(cand)                               # [B,L,C]
        h = C // self.n_heads
        B, L, S, D = path.shape
        qh = q.view(B, L, self.n_heads, h)                    # [B,L,h,hd]
        kh = path.view(B, L, S, self.n_heads, h)              # [B,L,S,h,hd]
        scores = torch.einsum('blhd,blshd->blhs', qh, kh) / (h ** 0.5)
        w = torch.softmax(scores, dim=-1)                     # [B,L,h,S]
        out = torch.einsum('blhs,blshd->blhd', w, kh).reshape(B, L, D)
        h2 = cand + out
        h2 = h2 + self.ffn(self.dec_norm(h2))
        return h2

    def logits(self, bev_history, ego_status, command):
        bev = self.fused_bev(bev_history)                     # [B,C,50,50]
        cand = self.candidate_queries(bev_history.shape[0],
                                      bev_history.device,
                                      ego_status, command)    # [B,L,C]
        h = self._decode(cand, bev)
        return self.imi_head(h).squeeze(-1)                   # [B,L]

    def plan(self, bev_history, ego_status, command):
        lg = self.logits(bev_history, ego_status, command)
        return self.vocab[lg.argmax(-1)]

    # ── persistence ───────────────────────────────────────────────────────
    def state(self):
        return {'model': self.state_dict(),
                'vocab': self.vocab.cpu(),
                'L': self.L}

    @classmethod
    def from_state(cls, sd):
        m = cls(vocab=sd['vocab'].numpy())
        m.load_state_dict(sd['model'])
        return m


class EgoVocabClosedLoop:
    """Closed-loop wrapper: token history -> plan (BevPlannerClosedLoop style).

    ``ckpt`` is a snapshot dict from ``VocabTrajScoringHead.state()``.
    ``bev_history`` [5,128,50,50] oldest..current, ``lcf`` [9] driven official
    lcf9, one-hot ``command`` [3]; follows the eval convention.
    """

    def __init__(self, ckpt='', device='cuda:0'):
        self.device = device
        sd = torch.load(ckpt, map_location='cpu')
        self.model = VocabTrajScoringHead.from_state(sd)
        self.model.to(device).eval()

    def plan(self, bev_history, lcf, command):
        bh = np.asarray(bev_history)
        lat = torch.from_numpy(bh[::-1].copy()).float().to(self.device) \
            .unsqueeze(0)                          # current-first [1,5,..]
        st = torch.from_numpy(np.asarray(lcf, np.float32)).to(self.device) \
            .unsqueeze(0)
        cmd = torch.from_numpy(np.asarray(command, np.float32)).to(self.device) \
            .unsqueeze(0)
        with torch.no_grad():
            plan = self.model.plan(lat, st, cmd)
        return plan.squeeze(0).cpu().numpy()
