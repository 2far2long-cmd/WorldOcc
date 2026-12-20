"""Trajectory -> control bridge (the HUGSIM gap #1 controller).

A planner (VAD/UniAD/occ-based) emits a standard 6-frame ``(x, y)`` trajectory
(3 s @ 0.5 s) in the ego-centred frame.  A controller decodes it into a low-level
``(acc, steer_rate)`` command for one 0.5 s frame of the ego env's kinematic
bicycle model.

Coordinate convention (matches the iLQR solver and ``ego_env``):
    * +x forward, +y left, heading measured from +x (CCW).
    * Plan waypoints are absolute positions in the ego-centred frame
      (ego at origin, heading 0 at the current time).

Controllers:
    * ``ILQRController``      — port of HUGSIM's ``sim/ilqr``: full-horizon
                                iLQR trajectory tracking on the bicycle model.
    * ``KinematicController`` — non-iterative analytic fit (the iLQR warm start):
                                velocities / headings / curvature from waypoints.

Also ``GtReplayPlanner``: the GT ego future in the current ego frame each step,
derived from ``curr_to_future_ego_rt`` (the same data source as
``gt_ego_fut_trajs``, re-expressed per step).
"""
import math
from dataclasses import dataclass

import numpy as np

from .ilqr.lqr import plan2control, lqr as lqr_solver


@dataclass
class EgoState:
    """Current ego kinematic status in the ego-centred frame (origin, yaw 0)."""
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0      # speed (m/s)
    steer: float = 0.0  # steering angle (rad)
    a: float = 0.0      # acceleration (m/s^2)


def build_plan_stats(plan, dt=0.5):
    """Convert ego-centred waypoints ``[N, 2]`` into an ``[N+1, 5]`` kinematic
    state reference ``[x, y, heading, v, steer]`` for the iLQR solver.

    Row 0 is the current pose (origin, heading 0); heading of each subsequent
    row comes from the direction of consecutive waypoints (v, steer are fitted
    by the iLQR warm start, so left at 0).
    """
    plan = np.asarray(plan, dtype=np.float64)
    n = plan.shape[0]
    stats = np.zeros((n + 1, 5), dtype=np.float64)
    stats[1:, :2] = plan

    prev = np.zeros(2)
    for i in range(n):
        d = plan[i] - prev
        rot = math.atan2(d[1], d[0])
        # No reversing expected: fold heading into (-pi/2, pi/2).
        rot = rot - np.pi if rot > np.pi / 2 else rot
        rot = rot + np.pi if rot < -np.pi / 2 else rot
        stats[i + 1, 2] = rot
        prev = plan[i]
    return stats


class TrajectoryController:
    """Interface: decode an ego-centred 6-frame plan into a (acc, steer_rate)
    command for one env frame."""

    def reset(self):
        """Discard episode state. Stateless controllers have nothing to clear."""

    def decode(self, state: EgoState, plan) -> tuple:
        raise NotImplementedError


def interpolate_plan(plan, substeps=1, horizon=6):
    """Interpolate the ``horizon`` waypoints (0.5 s apart) to ``substeps*horizon``
    waypoints at 0.5/substeps s (cubic spline), INCLUDING the t=0 origin so the
    fine reference aligns with the sim time axis.  ``build_plan_stats`` prepends
    the current pose at t=0, so the returned points start at t=dt_ctrl."""
    plan = np.asarray(plan, dtype=np.float64)
    n = plan.shape[0]
    if substeps <= 1:
        return plan
    from scipy.interpolate import CubicSpline
    t_gt = np.arange(n + 1, dtype=np.float64) * 0.5        # 0, 0.5, ..., n*0.5
    pts = np.vstack([np.zeros((1, 2)), plan])              # GT@t=0 is the origin
    cs = CubicSpline(t_gt, pts, axis=0)
    t_fine = np.linspace(0.5 / substeps, n * 0.5, n * substeps)
    return cs(t_fine)


class ILQRController(TrajectoryController):
    """HUGSIM-style full-horizon iLQR tracker (kinematic bicycle model).

    ``dt`` is the CONTROL time step (defaults to the env frame 0.5 s; for
    substep simulation pass the fine dt = DT/substeps).  ``substeps`` sets how
    many fine waypoints each coarse plan waypoint is interpolated to, and
    ``replan_every`` how many env substeps the iLQR solution is held (so the
    plan is re-solved at the 2 Hz cadence while controls are consumed at the
    fine step rate).
    """

    def __init__(self, dt=0.5, wheelbase=2.7, replan_every=1, substeps=1,
                 horizon=6, ilqr_iters=10, solver='numba', solve_horizon=None):
        self.dt = dt
        self.wheelbase = wheelbase
        self.substeps = max(1, int(substeps))
        self.replan_every = max(1, int(replan_every))
        self.horizon = horizon
        if solver == 'numba':
            from .numba_ilqr import NumbaILQRSolver
            self._solver = NumbaILQRSolver(
                dt=dt, wheelbase=wheelbase, max_iters=ilqr_iters,
                horizon=solve_horizon)
        else:
            from .ilqr.lqr import solver_params, warm_start_params
            from .ilqr.lqr_solver import ILQRSolver, ILQRSolverParameters
            fields = dict(vars(solver_params))
            fields['discretization_time'] = dt
            fields['max_ilqr_iterations'] = max(1, int(ilqr_iters))
            fields['max_solve_time'] = max(fields.get('max_solve_time') or 0.0,
                                           10 * dt)   # fine horizons need more time
            self._solver = ILQRSolver(
                solver_params=ILQRSolverParameters(**fields),
                warm_start_params=warm_start_params)
        self.reset()

    def reset(self):
        # A contact can end an episode partway through the current control block.
        self._controls = None
        self._steps_left = 0
        self._consume_index = 0

    def decode(self, state, plan):
        if self._controls is None or self._steps_left <= 0:
            fine = interpolate_plan(plan, self.substeps, self.horizon)
            stats = build_plan_stats(fine, self.dt)
            curr = np.array([state.x, state.y, state.yaw, state.v, state.steer])
            # The numpy solver returns a LIST of solution iterates (best =
            # the last); the numba solver returns a single solution object.
            sol = self._solver.solve(curr, stats)
            self._controls = (sol[-1] if isinstance(sol, (list, tuple))
                              else sol).input_trajectory
            self._steps_left = self.replan_every
            self._consume_index = 0
        i = self._consume_index
        self._consume_index += 1
        self._steps_left -= 1
        return float(self._controls[i, 0]), float(self._controls[i, 1])


class KinematicController(TrajectoryController):
    """Analytic fit of velocity / acceleration / steering from the waypoints.

    The iLQR warm start without the iterative optimization:
        v_k     = |waypoint spacing| / dt
        a       = (v_1 - v_0) / dt
        theta   = heading of each segment
        steer   = atan(L * theta_dot / v)   (bicycle curvature)
    """

    def __init__(self, dt=0.5, wheelbase=2.7):
        self.dt = dt
        self.wheelbase = wheelbase

    def decode(self, state: EgoState, plan):
        plan = np.asarray(plan, dtype=np.float64)
        n = plan.shape[0]
        if n == 0:
            return 0.0, 0.0
        pts = np.vstack([[0.0, 0.0], plan])
        segs = np.diff(pts, axis=0)
        vel = np.linalg.norm(segs, axis=-1) / self.dt
        heads = np.arctan2(segs[:, 1], segs[:, 0])

        acc_next = (vel[1] - vel[0]) / self.dt if len(vel) > 1 else 0.0
        theta_dot = (heads[1] - heads[0]) / self.dt if len(heads) > 1 else 0.0
        v_lin = max(float(vel[0]), 1e-3)
        steer_next = math.atan(self.wheelbase * theta_dot / v_lin)
        steer_rate = (steer_next - state.steer) / self.dt
        return float(acc_next), float(steer_rate)


def bicycle_integrate(p, yaw, velo, steer, acc, steer_rate, R, t, L, dt):
    """Integrate one frame of the kinematic bicycle model and warp to the next
    GT-frame coords (mirrors HUGSIM's env update order and ``EgoActorEnv``'s
    frame-t -> frame-(t+1) warp).

    Returns ``(xy_next, yaw_next, ego_vel, ego_w, disp, velo_next, steer_next)``
    where ``xy_next = R @ (p + disp) + t`` is the ego pose in the next frame's
    coords and ``yaw_next = yaw - step_yaw + dtheta`` is the heading there.
    """
    velo_next = velo + acc * dt
    steer_next = steer + steer_rate * dt
    dtheta = velo_next * math.tan(steer_next) / L * dt
    fwd = np.array([math.cos(yaw), math.sin(yaw)])
    disp = velo_next * fwd * dt
    new_xy = np.asarray(p, dtype=np.float64) + disp
    xy_next = R @ new_xy + t
    step_yaw = math.atan2(R[1, 0], R[0, 0])
    # Heading in the next frame's coords: own rotation (dtheta) composed with
    # the frame rotation (step_yaw) — verified against curr_to_future_ego_rt =
    # E_{t+1}^{-1} E_t, where a left turn gives step_yaw < 0 and dtheta > 0.
    yaw_next = yaw + step_yaw + dtheta
    ego_vel = R @ disp / dt
    ego_w = dtheta / dt
    return xy_next, yaw_next, ego_vel, ego_w, disp, velo_next, steer_next


def build_controller(name, dt=0.5, wheelbase=2.7, replan_every=1, substeps=1,
                     ilqr_iters=3, solver='numba', solve_horizon=None):
    """Factory for the configured controller (env/script convenience)."""
    name = (name or 'ilqr').lower()
    if name in ('ilqr', 'lqr', 'ilqrcontroller'):
        return ILQRController(dt=dt, wheelbase=wheelbase,
                              replan_every=replan_every, substeps=substeps,
                              ilqr_iters=ilqr_iters, solver=solver,
                              solve_horizon=solve_horizon)
    if name in ('kinematic', 'kinematiccontroller', 'fit'):
        return KinematicController(dt=dt, wheelbase=wheelbase)
    raise ValueError(f'Unknown controller: {name}')


def ego_centered_gt_traj(ego_rts, start=0, p_gt=(0.0, 0.0), yaw=0.0, n=6):
    """GT ego future (n waypoints) in the current ego-centred frame.

    ``ego_rts`` is ``curr_to_future_ego_rt`` (frame-k -> frame-(k+1)).  The GT
    ego rides the frame origins, so its future positions in the current frame
    are the cumulative transform origins; these are then re-centred at the ego
    pose ``(p_gt, yaw)``.  Same data as ``gt_ego_fut_trajs`` (step-0 coincides
    with ``cumsum(gt_ego_fut_trajs)`` up to the lidar/BEV frame mapping).
    """
    ego_rts = np.asarray(ego_rts, dtype=np.float64)
    p_gt = np.asarray(p_gt, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, s], [-s, c]])  # rotate world offset into ego frame

    T = np.eye(4)
    pts = []
    for k in range(n):
        idx = start + k
        if idx >= ego_rts.shape[0]:
            pts.append(pts[-1] if pts else np.zeros(2))
            continue
        R = ego_rts[idx, :2, :2]
        tr = ego_rts[idx, :2, 3]
        T2 = np.eye(4)
        T2[:2, :2] = R
        T2[:2, 3] = tr
        T = T2 @ T
        pts.append(rot @ (np.linalg.inv(T)[:2, 3] - p_gt))
    return np.array(pts, dtype=np.float64)


def route_polyline(ego_rts):
    """The GT ego route in the scene (world) frame.

    ``ego_rts`` is ``curr_to_future_ego_rt`` (frame-k -> frame-(k+1)); the GT
    ego rides the frame origins, so its world positions are the cumulative
    transform origins (the same family ``world._cum_T`` uses for the driven
    ``traj_world``).  Returns ``[m+1, 2]``: pose at every frame start.
    """
    ego_rts = np.asarray(ego_rts, dtype=np.float64)
    T = np.eye(4)
    pts = [T[:2, 3].copy()]
    for k in range(ego_rts.shape[0]):
        # ``curr_to_future_ego_rt`` maps the FUTURE frame to the CURRENT one
        # (W_{k+1}^{-1} @ W_k), so the world-frame route advances by the
        # INVERSE transforms, post-multiplied (matches ``world._cum_T``).
        T2 = np.eye(4)
        T2[:2, :2] = ego_rts[k, :2, :2]
        T2[:2, 3] = ego_rts[k, :2, 3]
        T = T @ np.linalg.inv(T2)
        pts.append(T[:2, 3].copy())
    return np.array(pts, dtype=np.float64)


def route_arc_length(ego_rts, driven_xy):
    """The arc-length (m) of the point on the GT route nearest the driven pose.

    Projects ``driven_xy`` (world frame, e.g. ``world.traj_world[-1]``) onto the
    GT route polyline and returns the distance along the route to the
    projection, clamped to [0, route_length].  This is the reward-side measure
    of "how far toward the destination" the ego has advanced; it is translation
    invariant, so any constant offset between the driven and GT world frames
    cancels.
    """
    pts = route_polyline(ego_rts)
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    p = np.asarray(driven_xy, dtype=np.float64)
    best_d = float('inf')
    best_i = 0
    best_t = 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        l2 = float(ab @ ab)
        t = 0.0 if l2 == 0.0 else np.clip(((p - a) @ ab) / l2, 0.0, 1.0)
        q = a + t * ab
        dd = float((p - q) @ (p - q))
        if dd < best_d:
            best_d, best_i, best_t = dd, i, t
    return float(cum[best_i] + best_t * segs[best_i])


class GtReplayPlanner:
    """Receding-horizon GT planner: the ego's own future GT trajectory in the
    current ego frame each env step (mirrors HUGSIM's ReplayPlanner).

    The env must expose ``ego_rts``, ``step_count``, ``_ego_gt_pose`` and
    ``_ego_yaw`` (yaw of the ego in the current GT frame).
    """

    def __init__(self, env, n=6):
        self.env = env
        self.n = n

    def _ego_yaw(self):
        yaw = getattr(self.env, '_ego_yaw', None)
        if yaw is None:
            yaw = 0.0
        return yaw

    def plan(self, obs=None):
        env = self.env
        return ego_centered_gt_traj(
            env.ego_rts, start=env.step_count,
            p_gt=env._ego_gt_pose[:2], yaw=self._ego_yaw(), n=self.n)
