"""Trivial and ego-state baselines: Go-Straight, Ego-MLP, AD-MLP.

Faithful reproductions of the simple prototypes in the BEV-Planner paper
("Is Ego Status All You Need for Open-Loop End-to-End Autonomous Driving?",
Li et al., CVPR 2024) and the AD-MLP paper ("Rethinking the Open-Loop
Evaluation of End-to-End Autonomous Driving in nuScenes", Zhai et al.,
NeurIPS 2022):

  * GoStraightPlanner — continue straight at the current speed (no perception,
    no learned weights);
  * EgoMlpPlanner    — the official BEV-Planner Ego-MLP (AD_mlp.py): an MLP
    from the 12-dim ``cat([gt_ego_lcf_feat(9), gt_ego_fut_cmd(3)])`` ego
    status to per-mode per-step deltas, trained by open-loop command-masked
    L1 regression on the GT;
  * AdMlpPlanner     — the pretrained AD-MLP: an MLP from the ego-status +
    past-trajectory window (21-dim = 7 steps x [vx, vy, w]) to the 6-frame
    plan; weights at ``third_party/mlp.pth``.

The BEV-Planner perception baseline adapted to the occupancy tokenizer is
implemented separately.  All plans are returned in the env frame
(x = forward, y = left).
"""
import os
import numpy as np
import torch
import torch.nn as nn

DT = 0.5


def _strip_prefix(state):
    """Remove the ``heads.plan.`` prefix used by the AD-MLP checkpoint."""
    out = {}
    for k, v in state.items():
        k = k.replace('heads.plan.', '', 1)
        out[k] = v
    return out


def count_layers(obj):
    if isinstance(obj, list):
        return 1 + max(count_layers(x) for x in obj)
    return 0


def admlp_features(ad, token):
    """Build the exact 21-dim AD-MLP input from the authors' data pkl
    (sorted keys, count_layers flatten): a(3) + cmd(3) + v(3) + x(12)."""
    d = ad[token]
    out = []
    for k in sorted(d.keys()):
        ele = d[k]
        if count_layers(ele) == 2:
            out += list(ele)
        else:
            out.append(ele)
    return np.asarray(out, np.float32).reshape(21)


class GoStraightPlanner:
    """Continue straight at the current forward speed (no learning)."""

    name = 'go-straight'

    def __init__(self, fut=6):
        self.fut = fut

    def plan(self, v0, **kwargs):
        v0 = float(np.abs(v0))
        t = np.arange(1, self.fut + 1) * DT
        return np.stack([v0 * t, np.zeros(self.fut)], -1)   # (x fwd, y left)


class EgoMlpPlanner(nn.Module):
    """Faithful port of the official BEV-Planner Ego-MLP (AD_mlp.py).

    Input: the 12-dim ``cat([gt_ego_lcf_feat(9), gt_ego_fut_cmd(3)])`` in the
    official lcf convention (see ``ego_mlp_lcf_feat``).  Architecture mirrors
    ``AD_MLP._init_layers`` (embed_dims=256, num_reg_fcs=2):
    Linear(12, 512) -> ReLU -> Linear(512, 512) -> ReLU -> Linear(512, 3*6*2),
    i.e. per-mode per-step deltas; the command selects the mode.  Trained by
    open-loop command-masked L1 regression on the GT
    (tools/train_ego_mlp.py)."""

    name = 'ego-mlp'
    EGO_STATUS_DIM = 12

    def __init__(self, hidden=512, fut=6, mode=3):
        super().__init__()
        self.fut = fut
        self.mode = mode
        self.net = nn.Sequential(
            nn.Linear(self.EGO_STATUS_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, mode * fut * 2))

    def forward(self, x):
        return self.net(x).reshape(-1, self.mode, self.fut, 2)

    @torch.no_grad()
    def plan(self, feat12, **kwargs):
        """12-dim input -> the command-mode cumulative plan [6, 2]."""
        x = torch.as_tensor(np.asarray(feat12, np.float64).reshape(1, -1),
                            dtype=torch.float32)
        pred = self.forward(x)[0]                       # [mode, fut, 2]
        idx = int(np.argmax(np.asarray(feat12).reshape(-1)[-3:]))
        return torch.cumsum(pred[idx], 0).cpu().numpy()


class AdMlpPlanner(nn.Module):
    """The pretrained AD-MLP: MLP from a 21-dim ego window (7 steps x
    [vx, vy, w]) to the 6-frame plan.  The input window is reconstructed as
    the past 5 steps, the current step and a constant-velocity next step;
    see the appendix for the reproducibility caveat."""

    name = 'ad-mlp'

    def __init__(self, ckpt='third_party/mlp.pth', fut=6, device='cpu'):
        super().__init__()
        self.fut = fut
        self.plan_head = nn.Sequential(
            nn.Linear(21, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 7 * 3))
        if ckpt and os.path.exists(ckpt):
            self.load_state_dict(
                _strip_prefix(torch.load(ckpt, map_location='cpu')))
        self.to(device)
        self.eval()

    @torch.no_grad()
    def plan(self, vel_seq, **kwargs):
        """``vel_seq``: the 21-dim AD-MLP input (from ``admlp_features``) or a
        (7, 3) [vx, vy, w] window -> 6-frame plan in the env frame
        (x = forward, y = left).  The AD-MLP outputs (a0, a1) with a1 =
        forward and a0 = -left, so the env frame is (a1, -a0)."""
        x = np.asarray(vel_seq, np.float64).reshape(1, 21)
        x = torch.as_tensor(x, dtype=torch.float32)
        out = self.plan_head(x).reshape(7, 3)[1:7]          # waypoints 2..7
        out = out[:, :2].cpu().numpy()
        return np.stack([out[:, 1], -out[:, 0]], -1)        # (x fwd, y left)


def build_ego_window(v0, w0, past_vels, n=7):
    """Assemble a (n, 3) [vx, vy, w] window from ``past_vels`` (past steps,
    newest last), the current velocity ``(v0, w0)`` and a constant-velocity
    extension.  ``vx`` = forward speed, ``vy`` = 0, ``w`` = yaw rate."""
    steps = []
    past = list(past_vels)[-(n - 2):]
    for p in past:
        steps.append([p[0], 0.0, p[1]])
    steps.append([float(v0), 0.0, float(w0)])
    steps.append([float(v0), 0.0, float(w0)])               # constant-velocity
    while len(steps) < n:
        steps.insert(0, [float(v0), 0.0, float(w0)])
    return np.stack(steps[:n], 0)


def ego_mlp_features(rt, gt_fut):
    """Build the 12-dim Ego-MLP input [vx, vy, ax, ay, w, L, W, v0, Kappa, cmd].

    ``rt``: the [n, 4, 4] driven egomotion; ``gt_fut``: (6, 2) GT future ego
    trajectory (env frame) used only to derive the navigation command.
    ``vx``/``vy`` are in the ego frame (the official lcf stores them in the
    global frame instead, so the closed-loop input is a slight distribution
    shift of the open-loop-trained model)."""
    def frame_vel(k):
        R, t = rt[k, :2, :2], rt[k, :2, 3]
        v = -R.T @ t / DT
        w = float(np.arctan2(R[1, 0], R[0, 0]) / DT)
        return np.array([v[0], v[1], w])

    vel = frame_vel(0)
    vel1 = frame_vel(min(1, len(rt) - 1))
    acc = (vel1 - vel) / DT
    onehot = ego_mlp_command(gt_fut)
    lcf = np.array([vel[0], vel[1], acc[0], acc[1], vel[2],
                    4.084, 1.85, float(np.linalg.norm(vel[:2])), 0.0],
                   np.float32)
    return np.concatenate([lcf, onehot]).astype(np.float32)


def ego_mlp_command(gt_fut):
    """Official BEV-Planner driving command from the GT plan.

    The official converter labels the mode from the final LATERAL offset
    (``ego_fut_trajs[-1][1]`` in the x-forward / y-left frame) with a 2 m
    threshold: ``>= 2 -> [1,0,0]``, ``<= -2 -> [0,1,0]``, else ``[0,0,1]``."""
    lat = float(np.asarray(gt_fut)[-1, 1])
    if lat >= 2.0:
        return np.array([1, 0, 0], np.float32)
    if lat <= -2.0:
        return np.array([0, 1, 0], np.float32)
    return np.array([0, 0, 1], np.float32)


def ego_mlp_lcf_feat(lcf9, gt_fut):
    """12-dim Ego-MLP input: ``cat([lcf(9), command(3)])`` in the official
    convention.

    ``gt_fut``: the (6, 2) cumulative GT ego trajectory; the command is
    derived from its final LATERAL offset with the official 2 m threshold
    (``ego_mlp_command``).  The official ``gt_ego_lcf_feat`` stores the
    velocity as ``[v*cos(yaw), -v*sin(yaw)]`` while our data prep stores it
    transposed (``[-v*sin(yaw), v*cos(yaw)]``), so the first two lcf
    components are swapped to recover the official convention the model was
    trained on."""
    lcf = np.asarray(lcf9, np.float32).reshape(9)
    cmd = ego_mlp_command(gt_fut)
    return np.concatenate([lcf[[1, 0, 2, 3, 4, 5, 6, 7, 8]], cmd]).astype(
        np.float32)
