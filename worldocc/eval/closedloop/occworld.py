"""Observed-history adapter for the optional OccWorld planner."""
import numpy as np

DT = 0.5


def gt_mode(env, n=3, th=0.2):
    """The GT driving mode at the current frame from the GT FUTURE ego motion
    (the next ``n`` frames, ~1.5 s): 0 = left turn, 1 = right turn, 2 = keep.

    Fallback used when the frame is not in the occ-world infos pkl.
    """
    t = env.world.step_count
    fwd = lat = 0.0
    for k in range(t, min(t + n, env.world._ego_rts.shape[0] - 1)):
        d = env.world._gt_disp(k)
        fwd += float(d[0])
        lat += float(d[1])
    if abs(lat) > th * max(fwd, 1.0):
        return 0 if lat < 0 else 1      # right / left (env y = +left)
    return 2


def occworld_gt_mode_window(env):
    gm = np.zeros((12, 3), np.float32)
    gm[:, gt_mode(env)] = 1.
    return gm


def _observed_history(obs):
    """The env's 5-frame observed occupancy history, newest last."""
    return [np.asarray(obs['bev_history'][k], np.uint8)
            for k in range(np.asarray(obs['bev_history']).shape[0])]


def occworld_inputs(env, obs, motion='oracle'):
    """OccWorld model inputs from the raw obs: (occ_seq, rel_poses, gt_mode).

    The occ window is the ego's OBSERVED history (bev_history padded to the 6
    conditioning frames + 6 filler repeats of the current view, whose content
    is ignored by the autoregressive model).  The ego-motion conditioning
    (6 displacements) comes from:
      * ``oracle``   — the GT ego displacement history built from the GT ego
                       motion (``world._gt_disp``), so OccWorld gets a FULL
                       6-frame conditioning even at episode start (the env's
                       ``ego_disp_gt`` rolling history is zero-padded there,
                       which made the model predict a degenerate stop plan).
      * ``observed`` — the ego's OWN driven displacement history
                       (``obs['ego_disp']``), warm-started by filling the
                       leading cold-start zeros with the first valid step.
    The route command is derived from the clip reference route.
    Missing history slots are padded with the current observation.
    """
    t = env.world.step_count
    obs_hist = _observed_history(obs)
    cond = []
    for s in range(6):
        ep_idx = t - (5 - s)                     # episode time of this slot
        obs_idx = 4 - (t - ep_idx)               # index in the env's 5-window
        if ep_idx >= 0 and 0 <= obs_idx < len(obs_hist):
            cond.append(obs_hist[obs_idx])
        else:
            cond.append(obs_hist[-1])
    hist6 = np.stack(cond)
    x = np.concatenate([hist6, np.repeat(hist6[-1:], 6, 0)], 0)  # [12,...]
    if motion == 'oracle':
        t = env.world.step_count
        cond = [env.world._gt_disp(k)
                for k in range(max(0, t - 5), t + 1)]
        while len(cond) < 6:
            cond.insert(0, cond[0])
        cond = np.asarray(cond, np.float64)
    else:
        cond = np.asarray(obs['ego_disp'][-6:], np.float64).copy()
        first = None
        for d in cond:
            if float(np.linalg.norm(d)) > 1e-6:
                first = d
                break
        if first is not None:
            for i in range(len(cond)):
                if float(np.linalg.norm(cond[i])) <= 1e-6:
                    cond[i] = first
    cond_occ = np.array([[-d[1], d[0]] for d in cond], np.float32)  # -> OccWorld
    rel = np.concatenate([cond_occ, np.repeat(cond_occ[-1:], 6, 0)], 0)
    gm = occworld_gt_mode_window(env)
    return x, rel, gm


def build_plan_from_obs(env, obs, planner, motion='oracle', vel_hist=None,
                        decode_occ=False):
    """Obs -> OccWorld plan [6,2] in the env frame (current ego-centred frame).

    See ``occworld_inputs`` for the input construction.
    """
    x, rel, gm = occworld_inputs(env, obs, motion)
    return planner.plan(x, rel, gm, to_env=True, decode_occ=decode_occ)
