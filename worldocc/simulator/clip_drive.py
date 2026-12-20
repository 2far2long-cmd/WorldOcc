"""Whole-clip scene-coordinate drive engine (Python mirror of ``sim.js``).

This is the shared low-level 20 Hz transition used by the migrated Bench
backend and the alignment tests against WorldOcc Drive.  Decisions remain at
2 Hz (one call integrates 10 x 50 ms ticks); ego dynamics use the standard
kinematic bicycle model and the recorded traffic comes from the static
clip-map plus its 20 Hz actor timeline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from .clip_map import (
    FREE, RES, SIZE, TICKS_PER_FRAME, TICK_HZ, ClipMap, TimelineActor,
    TrafficAgent, TrafficFrame, edited_layer, footprint, level_from_map,
    local_pose, overlaps, recorded_box, window_duration, wrap_angle,
)

# Garage specs match WorldOcc-Drive-Pages/sim.js.  Bench uses the standard car.
VEHICLES = {
    "car": dict(name="Car", maxSpeed=14.0, accel=3.0, brake=7.0,
                steer=0.52, steerRate=0.055, wheelbase=2.7,
                length=4.5, width=1.8),
    "bus": dict(name="Bus", maxSpeed=9.0, accel=1.8, brake=4.5,
                steer=0.38, steerRate=0.035, wheelbase=5.6,
                length=10.0, width=2.5),
    "truck": dict(name="Truck", maxSpeed=11.0, accel=2.0, brake=5.0,
                  steer=0.40, steerRate=0.04, wheelbase=5.0,
                  length=8.0, width=2.4),
    "motorcycle": dict(name="Motorcycle", maxSpeed=18.0, accel=4.5, brake=9.0,
                       steer=0.62, steerRate=0.07, wheelbase=1.5,
                       length=2.2, width=0.8),
    "bicycle": dict(name="Bicycle", maxSpeed=7.0, accel=2.2, brake=6.0,
                    steer=0.65, steerRate=0.08, wheelbase=1.2,
                    length=1.8, width=0.6),
}

DT = 0.05
FINISH_RADIUS = 2.0


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def pursue(actor, tx, ty, max_speed=12.0):
    """Recorded/scripted actor waypoint controller (mirror of ``pursue``)."""
    x, y, yaw, speed = actor
    dx, dy = tx - x, ty - y
    d = math.hypot(dx, dy)
    near = d < 0.05
    err = 0.0 if near else wrap_angle(math.atan2(dy, dx) - yaw)
    target = 0.0 if near else min(
        max_speed, math.sqrt(8.0 * d)) * max(0.0, math.cos(err))
    v = speed + _clamp(target - speed, -0.2, 0.15)
    a = yaw if near else yaw + 0.05 * _clamp(2.0 * err, -1.5, 1.5)
    return np.array([x + 0.05 * v * math.cos(a),
                     y + 0.05 * v * math.sin(a), a, v], dtype=np.float64)


def brake(pose, pedestrian: bool):
    x, y, a, v = pose
    speed = max(0.0, v - (2.0 if pedestrian else 4.0) * 0.05)
    return np.array([x + 0.05 * speed * math.cos(a),
                     y + 0.05 * speed * math.sin(a), a, speed],
                    dtype=np.float64)


def _replayed(timeline, tick: int, agents: Iterable[TrafficAgent]):
    if tick < 0 or tick >= len(timeline):
        return []
    controlled = {a.w["track"] for a in agents}
    return [a for a in timeline[tick].values() if a.id not in controlled]


def _actor_box(agent: TrafficAgent, pose) -> np.ndarray:
    w = agent.w
    return np.array([pose[0], pose[1], pose[2],
                     float(w["size"][1]), float(w["size"][0])],
                    dtype=np.float64)


class Intervention:
    """Windowed recorded-actor takeover matching ``Intervention`` in JS."""

    def __init__(self, level: dict):
        self.level = level
        self.agents: list[TrafficAgent] = []

    def advance(self, n: int, ego_xy, mode: str):
        k = n // TICKS_PER_FRAME
        meta = self.level["meta"]
        map_obj = self.level["map"]
        timeline = self.level["timeline"]
        if n % TICKS_PER_FRAME == 0:
            for w in ([] if mode == "learned" else meta.get("windows", [])):
                if k != int(w["start"]):
                    continue
                if any(a.w.get("track") == w["track"] for a in self.agents):
                    continue
                if self.level.get("repeat") and w["track"] not in timeline[n]:
                    continue
                (x, y), (tx, ty) = w["path"][0], w["path"][1]
                pose = np.array([x, y, w["yaw"],
                                 2.0 * math.hypot(tx - x, ty - y)],
                                dtype=np.float64)
                self.agents.append(TrafficAgent(w=w, pose=pose))
            if not self.agents:
                return
            grid = edited_layer(self.level, k + 1, self.agents)
            clean = map_obj.combined(k + 1, grid)
            self.clean = clean
            for agent in self.agents:
                w, pose = agent.w, agent.pose
                t = k - int(w["start"])
                agent.active = t < window_duration(w)
                if mode == "learned":
                    continue  # target was supplied by the learned policy
                if agent.active:
                    agent.target = (w["path"][t + 1] if mode == "normal"
                                    else ego_xy)
                else:
                    nxt = recorded_box(meta, timeline, k + 1, w)
                    now = recorded_box(meta, timeline, k, w)
                    aligned = False
                    if now is not None and nxt is not None:
                        x, y, a = pose[0], pose[1], pose[2]
                        aligned = (
                            math.hypot(now[0] - x, now[1] - y) < 2.0
                            and math.hypot(nxt[0] - now[0], nxt[1] - now[1]) > 0.1
                            and (nxt[0] - x) * math.cos(a)
                            + (nxt[1] - y) * math.sin(a) > 0.0)
                    agent.target = (float(nxt[0]), float(nxt[1])) if aligned else None
        other = _replayed(timeline, n + 1, self.agents)
        for agent in self.agents:
            w = agent.w
            pose = agent.pose.copy()
            agent.previous = pose.copy()
            target = getattr(agent, "target", None)
            nxt = (pursue(pose, target[0], target[1],
                          2.2 if int(w["label"]) == 7 else 12.0)
                   if target is not None else brake(pose, int(w["label"]) == 7))
            box = _actor_box(agent, nxt)
            blocked = (map_obj.clearance(nxt[0], nxt[1], nxt[2],
                                         box[3], box[4]) <= 0
                       or footprint(
                           self.clean,
                           local_pose(meta, k + 1, nxt[0], nxt[1], nxt[2]),
                           float(w["size"][0]), float(w["size"][1]),
                           map_obj, k + 1)["contact"]
                       or any(overlaps(box, other_a.box) for other_a in other)
                       or any(other_a is not agent and overlaps(
                           box, _actor_box(other_a, other_a.pose))
                           for other_a in self.agents))
            agent.pose = (np.array([pose[0], pose[1], pose[2], 0.0],
                                   dtype=np.float64) if blocked else nxt)


@dataclass
class DriveResult:
    state: np.ndarray
    frame: int
    status: str
    contact: bool
    truncated: bool
    tick: int
    actors: list = field(default_factory=list)


class ClipDrive:
    """20 Hz scene-coordinate ego/traffic drive mirroring WorldOcc Drive."""

    def __init__(self, map_obj: ClipMap, mode: str = "free", limit: int = 0,
                 traffic: str = "recorded", vehicle: str = "car",
                 challenge: bool = False):
        self.map = map_obj
        self.meta = map_obj.meta
        self.level = level_from_map(map_obj)
        self.level["recorded"] = True
        self.spec = dict(VEHICLES.get(vehicle, VEHICLES["car"]))
        self.length = float(self.spec["length"])
        self.width = float(self.spec["width"])
        self.mode = mode
        self.challenge = challenge
        self.replay = mode == "replay"
        self.limit = 0 if self.replay else limit
        self.trafficMode = traffic
        self.edit = Intervention(self.level) if traffic != "recorded" else None
        self.period = map_obj.period
        self.maxSpeed = float(self.spec["maxSpeed"])
        self.state = np.array([0.0, map_obj.route[0][0], map_obj.route[0][1],
                               map_obj.yaw[0], float(map_obj.meta.get("speed", 0.0)),
                               0.0, -1.0], dtype=np.float64)
        self.contact = False
        self.truncated = False
        self.status = ""
        self.frame = -1
        self._traffic = None
        self._traffic_key = None
        self.actor = None
        self.history = [dict(n=0, x=float(self.state[1]), y=float(self.state[2]),
                             heading=float(self.state[3]))]
        self.rc = 0.0

    @property
    def tick(self) -> int:
        return int(round(self.state[0]))

    def box(self, x, y, yaw):
        return np.array([x, y, yaw, self.length, self.width],
                        dtype=np.float64)

    def set_frame(self, k: int):
        agents = self.edit.agents if self.edit is not None else []
        key = (k, id(agents), len(agents))
        if self._traffic_key != key:
            frame = TrafficFrame(self.level, k, agents)
            # Preserve the same intervention agent objects.
            self._traffic = frame
            self._traffic_key = key
        self.frame = k
        return self._traffic

    def frame_index(self, tick: int, x: float) -> int:
        return max(0, min(int(math.floor(tick / TICKS_PER_FRAME)),
                          len(self.map.route) - 1))

    def check_motion(self, n: int, x: float, y: float, yaw: float) -> bool:
        _, px, py, pa = self.state[:4]
        frame = self._traffic
        k = self.frame
        t = (n - 10 * k) / 10.0
        start = frame.boxes(t, previous=True)
        end = frame.boxes(t, previous=False)
        def travel(a, b):
            return (math.hypot(a[0] - b[0], a[1] - b[1])
                    + abs(wrap_angle(a[2] - b[2]))
                    * math.hypot(a[3], a[4]) / 2.0)
        distance = travel(self.box(px, py, pa), self.box(x, y, yaw))
        steps = max(1, int(math.ceil(distance / 0.2)))
        for i in range(1, steps + 1):
            f = i / steps
            if frame.sample(px + f * (x - px), py + f * (y - py),
                            pa + f * (yaw - pa), self.width, self.length)["contact"]:
                return True
        for index, a in enumerate(start):
            b = end[index] if index < len(end) else None
            if a is None:
                if b is not None and overlaps(self.box(x, y, yaw), b):
                    return True
                continue
            if b is None:
                continue
            motion = distance + travel(a, b)
            if math.hypot(a[0] - px, a[1] - py) > (
                    motion + math.hypot(self.length, self.width) / 2.0
                    + math.hypot(a[3], a[4]) / 2.0):
                continue
            count = max(1, int(math.ceil(motion / 0.2)))
            for i in range(count + 1):
                f = i / count
                ego = self.box(px + f * (x - px), py + f * (y - py),
                               pa + f * (yaw - pa))
                other = np.array([
                    a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]),
                    a[2] + f * wrap_angle(b[2] - a[2]), a[3], a[4]],
                    dtype=np.float64)
                if overlaps(ego, other):
                    return True
        return False

    def advance(self, keys=()):
        """Advance one 50 ms tick using keyboard keys ('w','a','s','d')."""
        _, x, y, yaw, v, steer, exit_flag = self.state
        n = self.tick
        k = n // TICKS_PER_FRAME
        if self.edit is not None:
            self.edit.advance(n, (x, y), self.trafficMode)
            agent = self.edit.agents[-1] if self.edit.agents else None
            self.actor = None if agent is None else agent.pose
        spec = self.spec
        a = "a" in keys
        d = "d" in keys
        s = "s" in keys
        w = "w" in keys
        goal = spec["steer"] * (int(a) - int(d))
        v = _clamp(v + (-spec["brake"] if s else spec["accel"] if w else 0.0) * DT,
                   0.0, self.maxSpeed)
        steer += _clamp(goal - steer, -spec["steerRate"], spec["steerRate"])
        vx, vy = v * math.cos(yaw), v * math.sin(yaw)
        omega = v * math.tan(steer) / spec["wheelbase"]
        x += DT * vx
        y += DT * vy
        yaw += DT * omega
        n += 1
        frame = self.frame_index(n, x)
        pose_ref = local_pose(self.meta, frame, x, y, yaw)
        if self.map.clearance(x, y, yaw, self.length, self.width) <= 0:
            self.status = "Outside scene support"
            self.truncated = True
            return self.status
        # Recorded map transition: sample at the keyframe before and after.
        self.set_frame(k)
        self.contact |= self.check_motion(n, x, y, yaw)
        self.set_frame(frame)
        traffic = self._traffic
        if frame != k:
            self.contact |= (
                traffic.sample(x, y, yaw, self.width, self.length)["contact"]
                or any(overlaps(self.box(x, y, yaw), b)
                       for b in traffic.boxes(0)))
        if self.contact:
            self.status = "Obstacle contact"
        elif n >= self.period:
            self.status = "End of clip"
        self.state = np.array([n, x, y, yaw, v, steer, exit_flag],
                              dtype=np.float64)
        return self.status

    def step(self, keys=(), steps=0, reset_status=True):
        """Advance ``steps`` ticks, or until a terminal status is reached."""
        if reset_status:
            self.status = ""
        remaining = int(steps)
        while remaining > 0 and not self.status:
            self.advance(keys)
            remaining -= 1
        _, x, y, yaw = self.state[:4]
        frame = self.frame_index(self.tick, x)
        traffic = self.set_frame(frame)
        overlay = traffic.overlay((self.tick, x, y, yaw))
        layer = traffic.render(self.tick % 10 / 10.0)
        sparse, info = self.map.render((self.tick, x, y, yaw), layer,
                                       overlay)
        return dict(
            sparse=sparse, info=info,
            state=self.state.copy(), frame=frame, status=self.status,
            contact=self.contact, truncated=self.truncated,
            tick=self.tick, actor=self.actor,
            actors=[a.pose[:2].copy() for a in (self.edit.agents if self.edit else [])],
        )
