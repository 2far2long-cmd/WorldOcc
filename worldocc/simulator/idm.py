"""Built-in non-learned traffic modes for WorldOcc: Static, Recorded, and IDM.

Implements the Intelligent Driver Model (Treiber et al., 2000) along each
actor's reference polyline with strict forward-only kinematics (v >= 0),
preventing non-physical reverse pursuit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np

TRAFFIC_MODES = ("static", "recorded", "idm")
TRAFFIC_LABELS = frozenset({2, 3, 4, 5, 6, 7, 9, 10})
GROUND_LABELS = frozenset({11, 12, 13, 14})


def strip_traffic_from_grid(
    grid: np.ndarray,
    flags: Optional[np.ndarray] = None,
    free_label: int = 17,
) -> np.ndarray:
    """Return a copy of static map ``grid`` (nx, ny, depth) with all traffic
    classes (labels 2..7, 9, 10) erased and empty ground columns infilled from
    local neighboring ground labels (defaulting to road label 11 at z=1).
    """
    out = np.array(grid, copy=True)
    nx, ny, depth = out.shape
    is_traffic = np.isin(out, list(TRAFFIC_LABELS))
    had_traffic = is_traffic.any(axis=2)
    out[is_traffic] = np.uint8(free_label)
    has_ground = np.isin(out, list(GROUND_LABELS)).any(axis=2)
    need_fill = had_traffic & ~has_ground
    if flags is not None:
        need_fill &= (flags > 0)
    xs, ys = np.nonzero(need_fill)
    z_lim = min(4, depth)
    for i, j in zip(xs.tolist(), ys.tolist()):
        fill_lbl, fill_z = 11, min(1, depth - 1)
        found = False
        for r in range(1, 5):
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if abs(di) != r and abs(dj) != r:
                        continue
                    ni, nj = i + di, j + dj
                    if 0 <= ni < nx and 0 <= nj < ny:
                        for z in range(z_lim):
                            c = int(out[ni, nj, z])
                            if c in GROUND_LABELS:
                                fill_lbl, fill_z = c, z
                                found = True
                                break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        out[i, j, fill_z] = np.uint8(fill_lbl)
    return out


@dataclass
class IDMParams:
    """Standard Intelligent Driver Model (Treiber et al., 2000) parameters."""
    v0: float = 12.0       # desired free-road speed (m/s)
    s0: float = 2.0        # minimum standstill bumper-to-bumper gap (m)
    T: float = 1.5         # desired time headway (s)
    a_max: float = 2.0     # maximum acceleration (m/s^2)
    b_comf: float = 3.0    # comfortable deceleration (m/s^2)
    b_max: float = 6.0     # emergency deceleration cap (m/s^2)
    delta: float = 4.0     # acceleration exponent
    lane_half_width: float = 1.8  # lateral corridor for lead-vehicle detection (m)
    lookahead_m: float = 50.0     # longitudinal scan range (m)


def idm_acceleration(
    v: float,
    lead_gap: Optional[float],
    lead_v: Optional[float],
    params: IDMParams = IDMParams(),
) -> float:
    """Compute longitudinal IDM acceleration (m/s^2) for a forward-moving vehicle.

    Parameters
    ----------
    v:
        Current longitudinal speed (m/s), clamped to >= 0.
    lead_gap:
        Bumper-to-bumper distance s > 0 to the nearest lead obstacle in the
        forward corridor, or None if the lane ahead is clear.
    lead_v:
        Longitudinal speed of the lead obstacle along the actor's heading (m/s).
    """
    v = max(0.0, float(v))
    v0 = max(0.5, float(params.v0))
    free_term = 1.0 - (v / v0) ** params.delta
    if lead_gap is None or lead_gap > params.lookahead_m:
        return float(np.clip(params.a_max * free_term, -params.b_max, params.a_max))
    s = max(0.1, float(lead_gap))
    dv = v - (0.0 if lead_v is None else float(lead_v))
    s_star = params.s0 + max(
        0.0,
        v * params.T + (v * dv) / (2.0 * math.sqrt(params.a_max * params.b_comf)),
    )
    acc = params.a_max * (free_term - (s_star / s) ** 2)
    return float(np.clip(acc, -params.b_max, params.a_max))


def nearest_lead_in_corridor(
    pose: Tuple[float, float, float, float],
    ego_length: float,
    obstacles: Iterable[Tuple[float, float, float, float, float]],
    params: IDMParams = IDMParams(),
) -> Tuple[Optional[float], Optional[float]]:
    """Find the closest obstacle ahead in the actor's forward lane corridor.

    Parameters
    ----------
    pose:
        ``(x, y, yaw, speed)`` of the controlled actor.
    ego_length:
        Length of the controlled actor (m).
    obstacles:
        Iterable of ``(ox, oy, oyaw, ospeed, olength)`` for ego and other actors.
    """
    x, y, yaw, _ = pose
    c, s = math.cos(yaw), math.sin(yaw)
    best_gap: Optional[float] = None
    best_v: Optional[float] = None
    for ox, oy, oyaw, ov, olen in obstacles:
        dx, dy = ox - x, oy - y
        lon = c * dx + s * dy
        lat = -s * dx + c * dy
        if lon <= 0.0 or abs(lat) > params.lane_half_width:
            continue
        gap = lon - 0.5 * (ego_length + olen)
        if gap <= 0.0:
            gap = 0.05
        if gap <= params.lookahead_m and (best_gap is None or gap < best_gap):
            best_gap = gap
            best_v = ov * math.cos(oyaw - yaw)
    return best_gap, best_v


def step_idm_along_path(
    s_arc: float,
    v: float,
    path_xy: np.ndarray,
    arc_s: np.ndarray,
    dt: float,
    actor_length: float,
    obstacles: Iterable[Tuple[float, float, float, float, float]],
    params: IDMParams = IDMParams(),
) -> Tuple[float, float, float, float, float]:
    """Advance an IDM actor forward along its reference polyline for ``dt`` s.

    Strictly enforces ``v >= 0`` (no reverse driving). Returns
    ``(new_s_arc, new_v, x, y, yaw)``.
    """
    x, y, yaw = _interp_path(path_xy, arc_s, s_arc)
    lead_gap, lead_v = nearest_lead_in_corridor(
        (x, y, yaw, v), actor_length, obstacles, params
    )
    acc = idm_acceleration(v, lead_gap, lead_v, params)
    v_new = max(0.0, float(v) + acc * dt)
    s_new = min(float(arc_s[-1]), s_arc + 0.5 * (max(0.0, float(v)) + v_new) * dt)
    xn, yn, yawn = _interp_path(path_xy, arc_s, s_new)
    return s_new, v_new, xn, yn, yawn


def _interp_path(path_xy: np.ndarray, arc_s: np.ndarray, s_query: float):
    s_q = float(np.clip(s_query, arc_s[0], arc_s[-1]))
    idx = int(np.searchsorted(arc_s, s_q, side="right")) - 1
    idx = max(0, min(idx, len(arc_s) - 2))
    ds = max(1e-6, float(arc_s[idx + 1] - arc_s[idx]))
    alpha = (s_q - float(arc_s[idx])) / ds
    p0, p1 = path_xy[idx], path_xy[idx + 1]
    x = float(p0[0] + alpha * (p1[0] - p0[0]))
    y = float(p0[1] + alpha * (p1[1] - p0[1]))
    yaw = math.atan2(float(p1[1] - p0[1]), float(p1[0] - p0[0]))
    return x, y, yaw
