"""Closed-loop metrics from whole-clip world snapshots.

Metrics consume facts recorded by the clip simulator.

* NC: contact events checked at 20 Hz inside each decision interval;
* DAC: effective observed ground (clip-map inferred/filled columns excluded);
* TTC: constant-velocity ego extrapolation at +0.5 s / +1.0 s against the
  scene-coordinate actor boxes at those actual future ticks;
* Comfort: HUGSIM kinematic bounds over the driven poses with their actual
  timestamps (a short terminating step is not stretched to 0.5 s);
* RC: 1 on a finish, otherwise route progress of the last valid pose.

Scores follow the same family as HUGSIM PDMS x RC (percent at aggregation).
"""
from __future__ import annotations

import math

import numpy as np

from worldocc.metrics.closedloop_metrics import (
    BOUNDS, DT, SCORE_WEIGHTS, TTC_HORIZONS, route_completion,
)
from worldocc.simulator.clip_map import footprint, local_pose, overlaps


def _timed_kinematics(xy, yaw, times):
    xy = np.asarray(xy, dtype=np.float64)
    yaw = np.asarray(yaw, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if len(xy) < 2:
        return None
    dt = np.diff(times)
    # Drop zero-duration duplicate samples (coverage-truncated terminal step).
    ok = dt > 1e-9
    if not np.all(ok):
        idx = np.r_[True, ok]
        xy, yaw, times = xy[idx], yaw[idx], times[idx]
        dt = np.diff(times)
    if len(xy) < 2:
        return None
    dx = np.diff(xy[:, 0]) / dt
    dy = np.diff(xy[:, 1]) / dt
    speed = np.hypot(dx, dy)
    dyaw = np.arctan2(np.sin(np.diff(yaw)), np.cos(np.diff(yaw))) / dt
    out = {
        "speed": speed,
        "yaw_rate": dyaw,
        "yaw_accel": np.zeros(0),
        "lon_accel": np.zeros(0),
        "lon_jerk": np.zeros(0),
        "lat_accel": np.zeros_like(speed),
    }
    if len(dt) >= 2:
        mid = (dt[:-1] + dt[1:]) / 2.0
        if np.all(mid > 1e-9):
            acc = np.diff(speed) / mid
            yaw_acc = np.diff(dyaw) / mid
            out["lon_accel"] = acc
            out["yaw_accel"] = yaw_acc
            if len(acc) >= 2:
                mid2 = (times[2:] - times[:-2]) / 2.0
                # interval between acceleration samples is half the outer gap
                jerk_dt = (dt[:-2] + dt[1:-1] + dt[2:]) / 3.0
                jerk_dt = np.maximum(jerk_dt, 1e-9)
                out["lon_jerk"] = np.diff(acc) / jerk_dt
    return out


def is_comfortable_timed(xy, yaw, times):
    if len(xy) < 4:
        return 1.0
    kin = _timed_kinematics(xy, yaw, times)
    if kin is None:
        return 1.0
    checks = [
        np.all(np.abs(kin["lat_accel"]) <= BOUNDS["max_abs_lat_accel"]),
        np.all(kin["lon_accel"] <= BOUNDS["max_lon_accel"]),
        np.all(kin["lon_accel"] >= BOUNDS["min_lon_accel"]),
        np.all(np.abs(kin["yaw_rate"]) <= BOUNDS["max_abs_yaw_rate"]),
        np.all(np.abs(kin["yaw_accel"]) <= BOUNDS["max_abs_yaw_accel"]),
        np.all(np.abs(kin["lon_jerk"]) <= BOUNDS["max_abs_lon_jerk"]),
    ]
    return 1.0 if all(checks) else 0.0


def dac_from_map(map_obj, pose, width, length, cache=None) -> float:
    """Drivable-area compliance on effective observed map ground."""
    x, y, yaw = pose[:3]
    k = max(0, min(int(math.floor(pose[3] / 10.0)) if len(pose) > 3
                   else 0, len(map_obj.route) - 1))
    if cache is not None:
        physics = cache.get(k)
        if physics is None:
            physics = map_obj.combined(k, map_obj.layer(k))
            cache[k] = physics
    else:
        physics = map_obj.combined(k, map_obj.layer(k))
    road = footprint(physics, local_pose(map_obj.meta, k, x, y, yaw),
                     width, length, map_obj, k)["road"]
    if road >= 0.5:
        return 1.0
    if road >= 0.3:
        return 0.5
    return 0.0


def _boxes_at_tick(map_obj, tick):
    if map_obj is None or tick < 0 or tick >= len(map_obj.timeline):
        return None
    return [a.box for a in map_obj.timeline[tick].values()]


def score_clip_episode(records, map_obj, route, ego_size,
                       initial_pose=None, initial_time=0.0, live_boxes=None):
    """Score one clip-backend episode from world snapshot records.

    ``records`` is the list of per-decision-step snapshot dicts collected by
    the runner (world pose, actual tick/time, contact flag, contact tick,
    world velocity, yaw rate, scene-support flag).
    Returns ``(per_step, agg, diagnostics)``.
    """
    width, length = float(ego_size[0]), float(ego_size[1])
    route = np.asarray(route, dtype=np.float64)
    if initial_pose is None:
        initial_pose = np.array([route[0][0], route[0][1],
                                 float(map_obj.yaw[0]) if map_obj is not None else 0.0])
    xy = [np.asarray(initial_pose[:2], dtype=np.float64)]
    times = [float(initial_time)]
    headings = [float(initial_pose[2]) if len(initial_pose) > 2 else 0.0]
    dac_cache = {}
    per_step = {}
    ttc_missing = 0
    first_contact_time = None
    contact_seen = False
    scene_support = False
    for i, rec in enumerate(records, start=1):
        pose = np.asarray(rec["world_pose"], dtype=np.float64)
        t = float(rec["time_s"])
        xy.append(pose[:2].copy())
        times.append(t)
        d = pose[:2] - xy[-2]
        if np.linalg.norm(d) > 1e-3:
            headings.append(float(math.atan2(d[1], d[0])))
        else:
            headings.append(headings[-1])

        contact = bool(rec.get("contact", False))
        if contact:
            contact_seen = True
            ct = rec.get("contact_tick")
            ct_time = (float(ct) * 0.05 if ct is not None else t)
            if first_contact_time is None:
                first_contact_time = ct_time
        nc = 0.0 if contact else 1.0
        # DAC on effective observed ground at the committed pose.
        dac = dac_from_map(map_obj, np.r_[pose, rec.get("tick", int(round(t * 20)))],
                           width, length, dac_cache) if map_obj is not None else 0.0

        # TTC against actual actor boxes at the future ticks (+0.5, +1.0 s).
        ttc = 1.0
        tick = int(rec.get("tick", round(t * 20)))
        vel = np.asarray(rec.get("world_velocity", [0.0, 0.0]), dtype=np.float64)
        yaw_rate = float(rec.get("yaw_rate", 0.0))
        for horizon in TTC_HORIZONS:
            ftick = tick + int(round(horizon * 20.0))
            future = (live_boxes.get(ftick) if live_boxes is not None
                      else _boxes_at_tick(map_obj, ftick))
            if future is None:
                ttc_missing += 1
                continue
            ego_future = np.array([
                pose[0] + vel[0] * horizon,
                pose[1] + vel[1] * horizon,
                pose[2] + yaw_rate * horizon,
                length, width], dtype=np.float64)
            if any(overlaps(ego_future, b) for b in future):
                ttc = 0.0
                break

        lo = max(0, i - 5)      # trailing window including current step
        c = is_comfortable_timed(np.asarray(xy[lo:i + 1]),
                                 np.asarray(headings[lo:i + 1]),
                                 np.asarray(times[lo:i + 1]))
        pdms = (nc * dac
                * (SCORE_WEIGHTS["ttc"] * ttc + SCORE_WEIGHTS["c"] * c)
                / (SCORE_WEIGHTS["ttc"] + SCORE_WEIGHTS["c"]))
        per_step[i] = {"nc": nc, "dac": dac, "ttc": ttc, "c": c,
                       "pdms": pdms}
        scene_support |= bool(rec.get("scene_support", False))

    pdms_mean = (float(np.mean([per_step[k]["pdms"] for k in per_step]))
                 if per_step else 0.0)
    # Only the simulator can award a finish. Projection alone can also
    # reach the end of the polyline far outside the goal radius.
    finished = bool(records) and records[-1].get("term_reason") == "finish"
    projected_rc = route_completion(xy[-1], route)
    rc = 1.0 if finished else projected_rc
    valid_duration = float(times[-1])
    diag = {
        "projected_rc": float(projected_rc),
        "episode_has_contact": bool(contact_seen),
        "first_contact_time": first_contact_time,
        "valid_duration": valid_duration,
        "scene_support": bool(scene_support),
        "ttc_missing_horizons": int(ttc_missing),
        "n_records": len(records),
    }
    return per_step, {"pdms_mean": pdms_mean, "rc": float(rc),
                      "driving_score": pdms_mean * float(rc)}, diag
