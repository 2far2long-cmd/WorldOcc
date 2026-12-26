"""Whole-scene Bench dynamics. Decisions run at 2 Hz and motion at 20 Hz."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from dataclasses import dataclass
from .clip_map import (
    FREE, RES, SIZE, TICKS_PER_FRAME, ClipMap, TrafficFrame,
    edited_layer, level_from_map, load_clip_map, local_pose, overlaps,
    wrap_angle,
)
from .traj_controller import EgoState, build_controller, ego_centered_gt_traj

DT = 0.5
FINISH_RADIUS_M = 2.0
FINISH_PROGRESS = 0.95
EGO_HIST_LEN = 12

def yaw_to_quaternion(yaw):
    """Convert yaw angle(s) to quaternion [w, 0, 0, z]."""
    yaw = np.asarray(yaw)
    w = np.cos(yaw / 2.0)
    z = np.sin(yaw / 2.0)
    out = np.zeros(yaw.shape + (4,), dtype=np.float64)
    out[..., 0] = w
    out[..., 3] = z
    return out


def quaternion_to_yaw(q):
    """Extract yaw from quaternion [w, x, y, z]."""
    return math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]),
                      1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))

@dataclass
class EgoObsState:
    """The ego's kinematic state (bicycle model) in the current GT frame."""
    pose_gt: np.ndarray = None      # [6] x, y, qw, qx, qy, qz
    yaw: float = 0.0
    velo: float = 0.0
    steer: float = 0.0
    acc: float = 0.0
    velocity: np.ndarray = None     # [3] w, vx, vy in the observed frame


# ── Pure geometry helpers (single source of truth) ────────────────────────


def pose_to_rt(xy, yaw):
    """4x4 transform of a pose ``(xy, yaw)`` in a GT frame's coordinates.

    Used for temporal alignment of planner features.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    rt = np.eye(4, dtype=np.float64)
    rt[0, 0] = c
    rt[0, 1] = -s
    rt[0, 3] = float(xy[0])
    rt[1, 0] = s
    rt[1, 1] = c
    rt[1, 3] = float(xy[1])
    return rt




def _ref_pose_at_tick(meta, tick: int):
    """Interpolated recorded reference pose at a 20 Hz tick."""
    route = np.asarray(meta["route"], dtype=np.float64)
    yaw = np.asarray(meta["yaw"], dtype=np.float64)
    k = int(math.floor(tick / TICKS_PER_FRAME))
    k = max(0, min(k, len(route) - 1))
    f = (tick - k * TICKS_PER_FRAME) / float(TICKS_PER_FRAME)
    if k >= len(route) - 1:
        return route[k], float(yaw[k]), k
    nxt = min(k + 1, len(route) - 1)
    p = route[k] + f * (route[nxt] - route[k])
    a = yaw[k] + f * wrap_angle(yaw[nxt] - yaw[k])
    return p, float(a), k


class ClipWorldState:
    """Ego dynamics on a reconstructed static map and actor timeline."""

    def __init__(self, *, clip_root=None, data_iter=None, controller="ilqr",
                 wheelbase=2.7, ego_sizes=(1.8, 4.5, 1.5), solver="numba",
                 ilqr_iters=3, solve_horizon=None, traffic=None):
        self.data_iter = data_iter
        self.traffic = traffic
        self.wheelbase = wheelbase
        self._ego_sizes = np.asarray(ego_sizes, dtype=np.float64)
        self.dt_ctrl = DT / TICKS_PER_FRAME
        self.controller = build_controller(
            controller, dt=self.dt_ctrl, wheelbase=wheelbase,
            replan_every=TICKS_PER_FRAME, substeps=TICKS_PER_FRAME,
            solver=solver, ilqr_iters=ilqr_iters, solve_horizon=solve_horizon)
        self.clip_root = (Path(clip_root).expanduser()
                          if clip_root is not None else None)
        self._clip_map = None
        self._clip_level = None
        self._ego_world = np.zeros(3, dtype=np.float64)
        self._actual_tick = 0
        self._last_step_substeps = 0
        self._bev_depth = 16
        self._clip_frame_cache = {}
        self._clip_contact_tick = None
        self._clip_contact_kind = ""

    @property
    def occ(self):
        return self._occ

    @property
    def actors(self):
        return self._actors

    @property
    def ego(self):
        return EgoObsState(pose_gt=self._ego_gt_pose.copy(), yaw=float(self._ego_yaw),
                           velo=float(self._velo), steer=float(self._steer),
                           acc=float(self._acc),
                           velocity=self.ego_velocity.copy())

    @property
    def ego_rts(self):
        return self._ego_rts

    @property
    def meta(self):
        return self._meta

    @property
    def scene_data(self):
        return self._scene_data

    @property
    def rt_prev(self):
        return self._rt_prev

    @property
    def cum_T(self):
        return self._cum_T

    @property
    def traj_world(self):
        return self._traj_world

    @property
    def occ_frames(self):
        return self._occ_frames

    @property
    def occ_history(self):
        return self._occ_history

    @property
    def ego_history(self):
        return self._ego_hist_yaw, self._ego_hist_vel, self._ego_hist_disp

    @property
    def step_count(self):
        return self._step_count

    @property
    def max_steps(self):
        return self._max_steps

    @property
    def events(self):
        return self._events

    @property
    def done(self):
        return self._done

    @property
    def truncated(self):
        return self._truncated

    @property
    def term_reason(self):
        return self._term_reason

    def get_obs(self):
        """The world-state observation ``{occ, ego, actors}``."""
        return {
            'occ': self._occ,
            'ego': self.ego,
            'actors': self._actors,
        }

    # ── Shared ego observers (used by both composed environments) ────

    def _gt_disp(self, k):
        """GT ego displacement frame ``k`` -> ``k+1`` (frame-k coords)."""
        k = min(max(k, 0), self._ego_rts.shape[0] - 1)
        R = self._ego_rts[k, :2, :2]
        tr = self._ego_rts[k, :2, 3]
        return -(R.T @ tr).astype(np.float32)

    def _gt_intent(self):
        """The one-hot route command from the GT future (the same 1-of-3
        protocol the Ego-MLP baseline receives) -- NOT the exact next ego
        pose, which would leak the GT trajectory into the observation."""
        from .clip_features import ego_mlp_command
        gt_fut = ego_centered_gt_traj(
            self._ego_rts, start=self._step_count, p_gt=(0, 0), yaw=0, n=6)
        return ego_mlp_command(gt_fut)

    def _ego_history_obs(self):
        """The rolling ego-motion history (``EGO_HIST_LEN`` rows, oldest first,
        ending at the CURRENT frame) in both the OBSERVED (driven) and GT
        versions -- the ego obs single source of truth.

        The DRIVEN ``ego_lcf`` rows are expressed in the SAME axes as the
        ``gt_ego_lcf_feat`` the Ego-MLP/BEV-Planner baselines consume: each
        row is ``[vx, vy, w]`` with ``[vx, vy]`` = the driven speed resolved on
        the ``cos(yaw + pi/2)`` axes of the ego's current global heading (the
        ego is ego-centred, so ``yaw = yaw(ego_rts[k])`` + the driven local
        yaw).  This keeps every ego planner's proprioception in one format;
        the RL ego gets no body-frame "format advantage".
        """
        n = EGO_HIST_LEN
        t = min(self._step_count, max(self._ego_rts.shape[0] - 1, 0))
        yaws = np.asarray(self._ego_hist_yaw, np.float64)

        vel = np.asarray(self._ego_hist_vel, np.float32)          # [N,3] [w,vx,vy]
        lcf = np.zeros((n, 3), np.float32)
        spd = np.hypot(vel[:, 1], vel[:, 2])
        for i in range(n):
            k = max(0, t - (n - 1 - i))
            R = self._ego_rts[k, :2, :2]
            yaw_g = float(math.atan2(R[1, 0], R[0, 0])) + float(yaws[i])
            c = math.cos(yaw_g + math.pi / 2.0)
            s = math.sin(yaw_g + math.pi / 2.0)
            lcf[i, 0] = spd[i] * c
            lcf[i, 1] = spd[i] * s
        lcf[:, 2] = vel[:, 0]
        cur_disp = (self.ego_velocity[1:] * DT).astype(np.float32)
        d_hist = np.asarray(self._ego_hist_disp[1:], np.float32)
        disp = np.concatenate([d_hist, cur_disp[None]])            # [N,2]
        rel = np.zeros((n, 4), np.float32)
        rel[0] = np.array([1., 0., 0., 0.], np.float32)
        rel[1:] = np.stack([
            yaw_to_quaternion(yaws[i] - yaws[i - 1]).astype(np.float32)
            for i in range(1, n)])

        return dict(ego_lcf=lcf, ego_disp=disp, ego_rel_rot=rel)

    def ego_obs(self, bev=None, bev_history=None, ego_type=4):
        """The complete EGO observation dict.

        ``bev``/``bev_history`` are the policy's encoded occ (frozen tokenizer
        latent) when available; otherwise the raw occupancy is used.  The
        ego-motion history, ego pose/velocity/class/size and intent come from
        the World itself; ``ego_type`` is the ego vehicle class (a per-policy
        choice).
        """
        h = self._ego_history_obs()
        base = {
            'bev': (np.asarray(bev) if bev is not None
                    else np.asarray(self._occ, np.uint8)),
            'bev_history': (np.asarray(bev_history) if bev_history is not None
                            else np.asarray(self._occ_history, np.uint8)),
            # The ego obs uses the actor_* keys (matching WorldOccEgoEnv) so
            # the shared WorldOccActorFeatureExtractor (used by the ego policy AND the
            # actor policy) works unchanged at eval — the ego IS the controlled
            # agent from the policy's view.
            'actor_pose': np.array([0., 0., 1., 0., 0., 0.], dtype=np.float32),
            'actor_velocity': np.asarray(self.ego_velocity, np.float32),
            'actor_class': np.array([int(ego_type)], dtype=np.int64),
            'actor_sizes': np.asarray(self._ego_sizes, np.float32),
            'ego_intent': self._gt_intent().astype(np.float32),
        }
        base.update(h)
        return base

    # -- asset lookup -------------------------------------------------
    def _scene_name(self, meta):
        for key in ("clip_scene", "scene_name"):
            if meta.get(key):
                return str(meta[key])
        raw_path = str(meta.get("occ_path", ""))
        parts = Path(raw_path).parts if raw_path else ()
        for part in reversed(parts):
            if part.startswith("scene-") and part[6:].isdigit():
                return part
        if meta.get("clip_map_path"):
            return Path(str(meta["clip_map_path"])).stem
        raise ValueError(
            "Cannot resolve clip scene name from batch img_metas; "
            "pass a batch with occ_path scene-XXXX or add clip_scene")

    def _resolve_map_path(self, meta) -> Path:
        if meta.get("clip_map_path"):
            p = Path(str(meta["clip_map_path"])).expanduser()
            if p.exists():
                return p
            raise FileNotFoundError(p)
        if self.clip_root is None:
            raise ValueError("clip backend requires clip_root")
        scene = self._scene_name(meta)
        for name in (f"{scene}.wmap", f"{scene}.actors.wmap"):
            p = self.clip_root / name
            if p.exists():
                return p
        raise FileNotFoundError(
            f"Clip map for {scene} not found under {self.clip_root}")

    # -- loading ------------------------------------------------------
    def _load_clip(self, batch, min_ep_steps=0):
        meta = batch if "img_metas" not in batch else batch["img_metas"].data
        map_path = self._resolve_map_path(meta)
        map_obj = load_clip_map(map_path)
        self._clip_map = map_obj
        self._clip_level = level_from_map(map_obj)
        if len(map_obj.route) < 2:
            raise ValueError("A clip requires at least two recorded poses")
        if self.traffic is not None:
            self.traffic.reset(self._clip_level)
        self.controller.reset()
        # TrafficFrame grids/boxes are scene-specific; never reuse frames from
        # the previous episode after env.reset().
        self._clip_frame_cache = {}
        self._meta = dict(meta)
        self._meta.setdefault("gt_ego_lcf_feat",
                              np.zeros((12, 3), np.float32))
        self._scene_data = batch
        route = map_obj.route
        yaw = map_obj.yaw
        self._max_steps = max(0, len(route) - 1)
        # Disable both gates for the whole clip if the start is already
        # inside the goal. This includes stationary and returning routes.
        # Delay GEOS loading until after the planner imports torch on GPU.
        from shapely.geometry import LineString
        self._finish_route = None
        self._finish_arc_m = None
        if math.hypot(*(route[-1] - route[0])) > FINISH_RADIUS_M:
            self._finish_route = LineString(route)
            self._finish_arc_m = self._finish_route.length * FINISH_PROGRESS

        # Per-step ego transforms E_{k+1}^{-1} E_k matching the dataset
        # convention used by the GT route and planners.
        rts = np.tile(np.eye(4, dtype=np.float64),
                      (max(self._max_steps, 1), 1, 1))
        for k in range(self._max_steps):
            a0, a1 = float(yaw[k]), float(yaw[k + 1])
            R0 = np.array([[math.cos(a0), -math.sin(a0)],
                           [math.sin(a0), math.cos(a0)]])
            R1 = np.array([[math.cos(a1), -math.sin(a1)],
                           [math.sin(a1), math.cos(a1)]])
            R = R1.T @ R0
            t = R1.T @ (route[k] - route[k + 1])
            rts[k, :2, :2] = R
            rts[k, :2, 3] = t
        self._ego_rts = rts
        self._n_prev = 0
        self._step_count = 0
        self._actual_tick = 0
        self._last_step_substeps = 0
        self._done = False
        self._truncated = False
        self._term_reason = ""
        self._events = {}
        self._rt_prev = np.eye(4)
        self._cum_T = np.eye(4)
        self._ego_world = np.array([route[0][0], route[0][1], yaw[0]],
                                   dtype=np.float64)
        self._ego_gt_pose = np.array([0., 0., 1., 0., 0., 0.],
                                     dtype=np.float64)
        self._ego_yaw = 0.0
        self._steer = 0.0
        self._acc = 0.0
        # Seed velocity from the first route segment.
        if self._max_steps > 0:
            R0 = rts[0, :2, :2]
            t0 = rts[0, :2, 3]
            v0 = -R0.T @ t0 / DT
            self._velo = float(np.linalg.norm(v0))
            self.ego_velocity = np.array(
                [math.atan2(R0[1, 0], R0[0, 0]) / DT,
                 v0[0], v0[1]], dtype=np.float32)
        else:
            self._velo = 0.0
            self.ego_velocity = np.zeros(3, dtype=np.float32)
        self._traj_world = [self._ego_world[:2].copy()]
        self._occ_frames = []
        self._ego_poses = [self._ego_gt_pose.copy()]
        self._actors = []
        self._occ = self._render_observation(0, self._ego_world[0],
                                             self._ego_world[1],
                                             self._ego_world[2])
        self._occ_frames.append(self._occ.copy())
        self._occ_history = np.stack([self._occ] * 5, axis=0)
        self._ego_hist_yaw = [0.0] * EGO_HIST_LEN
        self._ego_hist_vel = [self.ego_velocity.copy()] * EGO_HIST_LEN
        self._ego_hist_disp = [np.zeros(2, np.float32)] * EGO_HIST_LEN
        self._clip_contact_tick = None
        self._clip_contact_kind = ""
        return self._max_steps

    def load(self, batch, min_ep_steps=0):
        return self._load_clip(batch, min_ep_steps)

    def reset(self, seed=None):
        if self.data_iter is None:
            raise ValueError("Provide an iterator over clip metadata")
        self._load_clip(next(self.data_iter))
        return self.get_obs()

    # -- observation rendering ---------------------------------------
    def _frame(self, k: int, agents=None) -> TrafficFrame:
        agents = self.traffic.agents if self.traffic is not None else []
        key = (int(k), tuple(id(a) for a in agents))
        if key not in self._clip_frame_cache:
            self._clip_frame_cache[key] = TrafficFrame(
                self._clip_level, int(k), agents)
        return self._clip_frame_cache[key]

    def _render_observation(self, tick: int, x: float, y: float,
                            yaw: float) -> np.ndarray:
        map_obj = self._clip_map
        k = max(0, min(int(math.floor(tick / TICKS_PER_FRAME)),
                       len(map_obj.route) - 1))
        frame = self._frame(k, [])
        layer = frame.render((tick % TICKS_PER_FRAME) / float(TICKS_PER_FRAME))
        live = frame.overlay((tick, x, y, yaw))
        depth = max(16, map_obj.depth)
        out = map_obj.render_occ((tick, x, y, yaw), layer, live, depth=depth)
        if out.shape[2] != self._bev_depth:
            self._bev_depth = out.shape[2]
        return out

    def _check_tick_collision(self, k: int, j: int, px, py, pa,
                              x, y, yaw) -> bool:
        """Swept check for one 50 ms tick, mirroring ``Drive.checkMotion``."""
        frame = self._frame(k, [])
        tick = k * TICKS_PER_FRAME + j
        t = j / float(TICKS_PER_FRAME)
        start = frame.boxes(t, previous=True)
        end = frame.boxes(t, previous=False)
        L, W = float(self._ego_sizes[1]), float(self._ego_sizes[0])
        def box(cx, cy, cyaw):
            return np.array([cx, cy, cyaw, L, W], dtype=np.float64)
        def travel(a, b):
            return (math.hypot(a[0] - b[0], a[1] - b[1])
                    + abs(wrap_angle(a[2] - b[2]))
                    * math.hypot(a[3], a[4]) / 2.0)
        distance = travel(box(px, py, pa), box(x, y, yaw))
        steps = max(1, int(math.ceil(distance / 0.2)))
        for s in range(1, steps + 1):
            f = s / steps
            if frame.sample(px + f * (x - px), py + f * (y - py),
                            pa + f * (yaw - pa), W, L)["contact"]:
                return True
        for index, a in enumerate(start):
            b = end[index] if index < len(end) else None
            if a is None:
                if b is not None and overlaps(box(x, y, yaw), b):
                    return True
                continue
            if b is None:
                continue
            motion = distance + travel(a, b)
            if math.hypot(a[0] - px, a[1] - py) > (
                    motion + math.hypot(L, W) / 2.0
                    + math.hypot(a[3], a[4]) / 2.0):
                continue
            count = max(1, int(math.ceil(motion / 0.2)))
            for s in range(count + 1):
                f = s / count
                ego = box(px + f * (x - px), py + f * (y - py),
                          pa + f * (yaw - pa))
                other = np.array([
                    a[0] + f * (b[0] - a[0]),
                    a[1] + f * (b[1] - a[1]),
                    a[2] + f * wrap_angle(b[2] - a[2]), a[3], a[4]],
                    dtype=np.float64)
                if overlaps(ego, other):
                    return True
        # At the last tick of a decision interval the reference frame switches;
        # also test the new frame's sampled residual/static grid and boxes.
        if j == TICKS_PER_FRAME:
            nk = min(k + 1, len(self._clip_map.route) - 1)
            new_frame = self._frame(nk, [])
            if new_frame.sample(x, y, yaw, W, L)["contact"]:
                return True
            if any(overlaps(box(x, y, yaw), b)
                   for b in new_frame.boxes(0)):
                return True
        return False

    # -- decision step ------------------------------------------------
    def step(self, plan):
        from shapely.geometry import Point
        if self._done:
            raise RuntimeError("Reset before stepping a finished clip")
        assert 0 <= self._step_count < self._max_steps, "Episode done"
        plan = np.asarray(plan, dtype=np.float64).reshape(6, 2)
        map_obj = self._clip_map
        k = self._step_count
        start_tick = k * TICKS_PER_FRAME
        px, py, pyaw = (float(self._ego_world[0]), float(self._ego_world[1]),
                        float(self._ego_world[2]))
        x, y, yaw = px, py, pyaw
        v, steer, acc = float(self._velo), float(self._steer), float(self._acc)
        L, W = float(self._ego_sizes[1]), float(self._ego_sizes[0])
        contact = False
        contact_tick = None
        coverage_fail = False
        finished = False
        goal_x, goal_y = map_obj.route[-1]
        last_substeps = 0
        last_ego_w = 0.0
        last_ego_vel = np.zeros(2, dtype=np.float64)
        for j in range(1, TICKS_PER_FRAME + 1):
            state = EgoState(x=0.0, y=0.0, yaw=0.0, v=v, steer=steer, a=acc)
            acc_cmd, steer_rate = self.controller.decode(state, plan)
            acc = float(acc_cmd)
            v_next = v + acc * self.dt_ctrl
            steer_next = steer + steer_rate * self.dt_ctrl
            dtheta = v_next * math.tan(steer_next) / self.wheelbase * self.dt_ctrl
            x_next = x + v_next * math.cos(yaw) * self.dt_ctrl
            y_next = y + v_next * math.sin(yaw) * self.dt_ctrl
            yaw_next = yaw + dtheta
            # Whole-scene support: vehicle footprint must stay on covered map.
            if map_obj.clearance(x_next, y_next, yaw_next, L, W) <= 0:
                coverage_fail = True
                break
            if self.traffic is not None:
                self.traffic.advance(start_tick + j - 1, (x, y))
            if self._check_tick_collision(k, j, x, y, yaw,
                                          x_next, y_next, yaw_next):
                contact = True
                contact_tick = start_tick + j
            x, y, yaw = x_next, y_next, yaw_next
            v, steer = v_next, steer_next
            self._velo, self._steer, self._acc = v_next, steer_next, acc
            last_substeps = j
            last_ego_w = dtheta / self.dt_ctrl
            # Ego velocity in the reference frame at this tick.
            ref_p, ref_yaw, _ = _ref_pose_at_tick(map_obj.meta, start_tick + j)
            c, s = math.cos(-ref_yaw), math.sin(-ref_yaw)
            vxw, vyw = v_next * math.cos(yaw), v_next * math.sin(yaw)
            last_ego_vel = np.array([c * vxw - s * vyw,
                                     s * vxw + c * vyw], dtype=np.float64)
            # Check only committed poses. Contact wins on the same tick,
            # and a finish on the last tick takes precedence over timeout.
            if contact:
                break
            if self._finish_route is not None:
                # Project onto the continuous GT polyline as in route_completion.
                # The threshold is in metres, independent of reference speed.
                if (math.hypot(x - goal_x, y - goal_y) <= FINISH_RADIUS_M
                        or self._finish_route.project(Point(x, y)) >= self._finish_arc_m):
                    finished = True
                    break
        actual_tick = start_tick + (last_substeps if last_substeps else 0)
        self._actual_tick = actual_tick
        self._last_step_substeps = last_substeps
        self._clip_contact_tick = contact_tick
        self._clip_contact_kind = ("contact" if contact else
                                   "scene_support" if coverage_fail else "")

        # A partial interval commits exactly its accepted ticks.
        if last_substeps:
            self._ego_world = np.array([x, y, yaw], dtype=np.float64)
            self._ego_world[2] = yaw
            ref_pose, ref_yaw, ref_k = _ref_pose_at_tick(map_obj.meta,
                                                         actual_tick)
            dx, dy, dyaw = local_pose(map_obj.meta, ref_k,
                                      x, y, yaw)
            # local_pose uses the keyframe pose; account for interpolation
            # between keyframes when the terminating step is shorter.
            if actual_tick % TICKS_PER_FRAME:
                rp = np.asarray(ref_pose, dtype=np.float64)
                c, s = math.cos(ref_yaw), math.sin(ref_yaw)
                ddx, ddy = x - rp[0], y - rp[1]
                dx, dy = c * ddx + s * ddy, c * ddy - s * ddx
                dyaw = wrap_angle(yaw - ref_yaw)
            else:
                ref_k = min(ref_k, len(map_obj.route) - 1)
                ref_yaw = float(map_obj.yaw[ref_k])
                ref_pose = np.asarray(map_obj.route[ref_k], dtype=np.float64)
            self._ego_gt_pose = np.concatenate(
                [np.array([dx, dy], dtype=np.float64),
                 yaw_to_quaternion(dyaw)]).astype(np.float64)
            self._ego_yaw = float(dyaw)
            self.ego_velocity = np.array(
                [last_ego_w, last_ego_vel[0], last_ego_vel[1]],
                dtype=np.float32)
            self._traj_world.append(np.array([x, y], dtype=np.float64))
            # Update ego motion history exactly in the old frame semantics.
            R_old = (self._ego_rts[k, :2, :2] if k < len(self._ego_rts)
                     else np.eye(2))
            ego_disp = (R_old.T @ last_ego_vel) * DT
            self._ego_hist_yaw = (self._ego_hist_yaw + [self._ego_yaw])[-EGO_HIST_LEN:]
            self._ego_hist_vel = (self._ego_hist_vel
                                  + [self.ego_velocity.copy()])[-EGO_HIST_LEN:]
            self._ego_hist_disp = (self._ego_hist_disp
                                   + [np.asarray(ego_disp, np.float32).copy()])[-EGO_HIST_LEN:]
            self._occ = self._render_observation(actual_tick, x, y, yaw)
            self._occ_history = np.concatenate(
                [self._occ_history[1:], self._occ[None]], axis=0)
            self._occ_frames.append(self._occ.copy())
            self._ego_poses.append(self._ego_gt_pose.copy())
        self._step_count += 1
        timed_out = self._step_count >= self._max_steps and not (contact or finished)
        self._truncated = bool(coverage_fail or timed_out)
        self._done = bool(contact or finished or self._truncated)
        if contact:
            self._term_reason = "collision"
        elif coverage_fail:
            self._term_reason = "scene_support"
        elif finished:
            self._term_reason = "finish"
        elif timed_out:
            self._term_reason = "scene_end"
        else:
            self._term_reason = ""
        ref_p, ref_yaw, ref_k = _ref_pose_at_tick(map_obj.meta, actual_tick)
        margin = map_obj.clearance(x, y, yaw, L, W) if not coverage_fail else 0.0
        self._events = {
            "ego": {
                "xy_next": self._ego_gt_pose[:2].copy(),
                "yaw_next": float(self._ego_yaw),
                "ego_vel": last_ego_vel.copy(),
                "ego_w": float(last_ego_w),
                "disp": last_ego_vel * DT,
                "acc": float(self._acc),
                "velo_next": float(self._velo),
                "steer_next": float(self._steer),
                "rt": pose_to_rt(self._ego_gt_pose[:2], self._ego_yaw),
                "pos_0": np.array([x, y], dtype=np.float64),
                "out_of_range": False,
                "scene_support": bool(coverage_fail),
                "finished": finished,
                "coverage_margin": float(margin),
                "collision_frac": 1.0 if contact else 0.0,
                "gt_collision_frac": 1.0 if contact else 0.0,
                "collided": bool(contact),
                "actor_collision": False,
                "contact_tick": contact_tick,
                "tick": int(actual_tick),
                "substeps_taken": int(last_substeps),
                "world_pose": np.array([x, y, yaw], dtype=np.float64),
            },
            "actors": [],
        }
        return self.get_obs()
