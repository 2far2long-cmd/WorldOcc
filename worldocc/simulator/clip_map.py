"""Runtime for the whole-clip reconstructed scene assets used by WorldOcc Bench.

The binary ``.wmap`` package is produced by :mod:`tools.clip_map.build` and is
also consumed by WorldOcc Drive.  This module implements the same geometry and
20 Hz timeline rules in Python so the simulator can sample a *static scene
map* directly at any driven ego pose instead of warping the next recorded
frame.  It intentionally contains no dataset loader: callers provide the path
to an already verified clip-map package.

Coordinate conventions match ``WorldOcc-Drive-Pages/clip-map.js`` and
``recording.js``:

* one grid cell is 0.4 m; layer depth is ``meta["depth"]`` (12 for the browser
  assets, 16 for nuScenes Bench assets);
* grid cells are indexed ``[i, j, z]`` with ``axis = (arange(200) - 99.5)*0.4``
  in the ego frame (``+x`` forward, ``+y`` left);
* the static map lives in scene coordinates with integer floor index
  ``floor(x / 0.4)``; route positions in ``meta["route"]`` are scene-local;
* the simulation runs at 20 Hz ticks (50 ms); decisions are at 2 Hz (10 ticks).
"""
from __future__ import annotations

import gzip
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

SIZE = 200
CELLS = SIZE * SIZE
RES = 0.4
FREE = 17
RANGE = 40.0
AXIS = (np.arange(SIZE, dtype=np.float64) - 99.5) * RES
TICK_HZ = 20
TICKS_PER_FRAME = 10
GAP_TICKS = 20
EXTENSION_TICKS = 10

DYNAMIC = np.isin(np.arange(18), [2, 3, 4, 5, 6, 7, 9, 10])
VEHICLES = (3, 4, 5, 9, 10)


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def overlaps(a, b) -> bool:
    """Oriented-box overlap; boxes are ``[x, y, yaw, length, width]``."""
    for heading in (a[2], b[2]):
        for angle in (heading, heading + math.pi / 2):
            def radius(p):
                return (abs(math.cos(angle - p[2])) * p[3]
                        + abs(math.sin(angle - p[2])) * p[4]) * 0.5
            if abs((a[0] - b[0]) * math.cos(angle)
                   + (a[1] - b[1]) * math.sin(angle)) > radius(a) + radius(b):
                return False
    return True


def local_pose(meta, k: int, x: float, y: float, yaw: float):
    """Express scene pose ``(x, y, yaw)`` in route-frame ``k`` coordinates."""
    rx, ry = meta["route"][k]
    a = meta["yaw"][k]
    c, s = math.cos(a), math.sin(a)
    return [c * (x - rx) + s * (y - ry),
            c * (y - ry) - s * (x - rx),
            yaw - a]


def stamp_body(grid: np.ndarray, pose, body, label: int) -> None:
    """Stamp an actor voxel template into an ego-frame dense grid."""
    if body is None or len(body) == 0:
        return
    x, y, yaw = pose[:3]
    body = np.asarray(body, dtype=np.float64)
    if body.ndim != 2 or body.shape[1] != 3:
        return
    c, s = math.cos(yaw), math.sin(yaw)
    r = np.floor(100 + (x + c * body[:, 0] - s * body[:, 1]) * 2.5).astype(int)
    q = np.floor(100 + (y + s * body[:, 0] + c * body[:, 1]) * 2.5).astype(int)
    z = body[:, 2].astype(int)
    ok = (r >= 0) & (r < SIZE) & (q >= 0) & (q < SIZE) & (z >= 0) & (z < grid.shape[2])
    grid[r[ok], q[ok], z[ok]] = label


def capture_body(grid: np.ndarray, pose, length: float, width: float, label: int):
    """Remove and return a labelled actor body from a route-frame grid."""
    x, y, yaw = pose[:3]
    c, s = math.cos(yaw), math.sin(yaw)
    radius = (math.hypot(length, width) / 2 + 0.6) * 2.5
    row, col = 100 + x * 2.5, 100 + y * 2.5
    r0, r1 = max(0, int(math.floor(row - radius))), min(SIZE, int(row + radius))
    c0, c1 = max(0, int(math.floor(col - radius))), min(SIZE, int(col + radius))
    body = []
    if r0 >= r1 or c0 >= c1:
        return body
    ii, jj = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
    dx = (ii - 99.5) * RES - x
    dy = (jj - 99.5) * RES - y
    u = c * dx + s * dy
    v = c * dy - s * dx
    inside = (np.abs(u) <= length / 2 + 0.4) & (np.abs(v) <= width / 2 + 0.4)
    for i, j, ui, vi in zip(ii[inside], jj[inside], u[inside], v[inside]):
        zs = np.flatnonzero(grid[i, j, :] == label)
        for z in zs:
            body.append([float(ui), float(vi), int(z)])
            grid[i, j, z] = FREE
    return body


def reclaim(grid: np.ndarray, meta, k: int, actor) -> bool:
    """Remove a residual actor body from a frame's residual traffic layer."""
    box = actor.box
    p = local_pose(meta, k, box[0], box[1], box[2])
    return bool(capture_body(grid, p, box[3], box[4], actor.label))


@dataclass
class TimelineActor:
    """One actor observation at a 20 Hz simulation tick."""
    id: int
    label: int
    body: object
    box: np.ndarray
    heading: Optional[float] = None
    linked: bool = False
    prior_id: Optional[int] = None
    kind: str = ""
    reclaimed: bool = False

    def copy_with(self, box, heading=None, kind="", linked=False):
        return TimelineActor(
            id=self.id, label=self.label, body=self.body,
            box=np.asarray(box, dtype=np.float64), heading=heading,
            linked=linked, prior_id=self.prior_id, kind=kind,
            reclaimed=self.reclaimed)


def _actor_body(actor: dict):
    """Visible body proxy when a sparse track has too few observed voxels."""
    length, width = actor["size"]
    body = actor.get("body") or []
    if len(body) >= max(4, length * width * 2):
        return np.asarray(body, dtype=np.float64)
    nx, ny = int(math.ceil(length / RES)), int(math.ceil(width / RES))
    voxels = []
    for i in range(nx):
        for j in range(ny):
            u = length * ((i + 0.5) / nx - 0.5)
            v = width * ((j + 0.5) / ny - 0.5)
            for z in range(2, 6):
                voxels.append([u, v, z])
    return np.asarray(voxels, dtype=np.float64)


def _endpoint_motion(path, edge: int, step: int):
    count = max(2, 8 // step)
    if len(path) <= count:
        return None
    def at(i):
        return path[len(path) - 1 - i] if edge == 1 else path[i]
    t, x, y, a = at(0)
    _, u, v = at(count)[:3]
    vx = (x - u) * edge / (count * step)
    vy = (y - v) * edge / (count * step)
    lo = hi = 0.0
    for i in range(1, count + 1):
        n, p, q, h = at(i)
        da = math.atan2(math.sin(h - a), math.cos(h - a))
        lo = min(lo, da)
        hi = max(hi, da)
        if ((t - n) != edge * i * step or hi - lo > 0.2
                or math.hypot(p - x - (n - t) * vx,
                              q - y - (n - t) * vy) > 0.15):
            return None
    speed = math.hypot(vx, vy)
    return (0.0, 0.0) if speed < 0.0125 else (vx, vy)


def _bridge(a, b, frm: int, to: int, step: int):
    path_a, path_b = a["path"], b["path"]
    n, x, y, h = path_a[frm]
    m, u, v, r = path_b[to]
    dt = m - n
    if dt <= 1 or dt > GAP_TICKS or a["label"] != b["label"]:
        return None
    dx, dy = (u - x) / dt, (v - y) / dt
    dh = math.atan2(math.sin(r - h), math.cos(r - h))
    if a is not b:
        if (step != 2 or a["size"] != b["size"]
                or abs(dh) > 0.15 or math.hypot(u - x, v - y) > 0.4
                or math.hypot(dx, dy) > 0.06):
            return None
        if any(abs(la - lb) > 0.03 for la, lb in zip(a["size"], b["size"])):
            return None
    elif (dt <= step or dt % step or abs(dh) > 0.5
          or math.hypot(dx, dy) > (0.15 if a["label"] == 7 else 0.8)):
        return None
    if frm - 1 < 0 or to + 1 >= len(path_b):
        return None
    before, after = path_a[frm - 1], path_b[to + 1]
    if n - before[0] != step or after[0] - m != step:
        return None
    tolerance = 0.075 if a["label"] == 7 else 0.15
    if (math.hypot((x - before[1]) / step - dx,
                   (y - before[2]) / step - dy) > tolerance
            or math.hypot((after[1] - u) / step - dx,
                          (after[2] - v) / step - dy) > tolerance):
        return None
    return dict(a=a, b=b, n=n, m=m, x=x, y=y, h=h,
                dx=dx, dy=dy, dh=dh / dt)


def eval_z_road_and_normal(hdr: dict, x, y):
    """Evaluate non-planar TRUE-Z road elevation ``z_road(x, y)`` and unit road normal.

    Implements the local tangent-plane weighted smooth surface (no global plane):
      z_road(x, y) = sum_k w_k(x, y) [z_k - (u_kx/u_kz)(x-x_k) - (u_ky/u_kz)(y-y_k)] / sum_k w_k
      w_k(x, y)    = exp(-d_k^2 / (2 * sigma^2)) / (d_k^2 + eps)
    Falls back to ``0.0`` and ``[0, 0, 1]`` for legacy v1/v3 headers lacking ``route_z``.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    scalar = (xa.ndim == 0 and ya.ndim == 0)
    bcast_x, bcast_y = np.broadcast_arrays(xa, ya)
    route = hdr.get("route")
    route_z = hdr.get("route_z", hdr.get("z"))
    if route is None or route_z is None or len(route) == 0 or len(route_z) != len(route):
        z_out = np.zeros_like(bcast_x, dtype=np.float64)
        n_out = np.zeros(bcast_x.shape + (3,), dtype=np.float64)
        n_out[..., 2] = 1.0
        if scalar:
            return float(z_out), n_out
        return z_out, n_out

    rxy = np.asarray(route, dtype=np.float64)
    rz = np.asarray(route_z, dtype=np.float64)
    route_up = hdr.get("route_up")
    if route_up is not None and len(route_up) == len(route):
        rup = np.asarray(route_up, dtype=np.float64)
    else:
        rup = np.zeros((len(route), 3), dtype=np.float64)
        rup[:, 2] = 1.0

    elev = hdr.get("elevation") or {}
    sigma = float(elev.get("sigma_m", 15.0))
    eps = float(elev.get("eps_m2", 0.05))
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    dx = bcast_x[..., None] - rxy[:, 0]
    dy = bcast_y[..., None] - rxy[:, 1]
    d2 = dx * dx + dy * dy
    logw = -d2 * inv_2s2
    logw = logw - np.max(logw, axis=-1, keepdims=True)
    w = np.exp(logw) / (d2 + eps)
    w_sum = np.sum(w, axis=-1)

    uz = np.where(np.abs(rup[:, 2]) < 1e-6, 1.0, rup[:, 2])
    z_tan = rz - (rup[:, 0] / uz) * dx - (rup[:, 1] / uz) * dy
    z_out = np.sum(w * z_tan, axis=-1) / w_sum

    n_out = np.einsum("...k,kj->...j", w, rup) / w_sum[..., None]
    n_norm = np.linalg.norm(n_out, axis=-1, keepdims=True)
    n_out = np.where(n_norm > 1e-8, n_out / np.where(n_norm > 1e-8, n_norm, 1.0), np.array([0.0, 0.0, 1.0]))
    if scalar:
        return float(z_out), n_out
    return z_out, n_out


def eval_z_road(hdr: dict, x, y):
    """Evaluate non-planar TRUE-Z road elevation ``z_road(x, y)`` in ``w0`` coordinates."""
    z_out, _ = eval_z_road_and_normal(hdr, x, y)
    return z_out


def build_truez_header_fields(route_xy, route_z, route_up,
                              sigma_m: float = 15.0, eps_m2: float = 0.05) -> dict:
    """Build backward-compatible TRUE-Z elevation header fields for ``.wmap``."""
    rxy = np.asarray(route_xy, dtype=np.float64)
    rz = np.asarray(route_z, dtype=np.float64)
    rup = np.asarray(route_up, dtype=np.float64)
    # Normalize up vectors
    norms = np.linalg.norm(rup, axis=1, keepdims=True)
    rup = np.where(norms > 1e-8, rup / np.where(norms > 1e-8, norms, 1.0), np.array([0.0, 0.0, 1.0]))
    # Optional global plane fallback metadata (diagnostic only; never used when route_z exists)
    if len(rxy) >= 3:
        A = np.column_stack([rxy[:, 0], rxy[:, 1], np.ones(len(rxy))])
        plane, *_ = np.linalg.lstsq(A, rz, rcond=None)
    else:
        plane = np.zeros(3, dtype=np.float64)
    tmp_hdr = {
        "route": rxy.tolist(),
        "route_z": rz.tolist(),
        "route_up": rup.tolist(),
        "elevation": {"mode": "local_tangent_blend", "sigma_m": sigma_m, "eps_m2": eps_m2},
    }
    zp = eval_z_road(tmp_hdr, rxy[:, 0], rxy[:, 1])
    max_res_mm = float(np.max(np.abs(zp - rz))) * 1000.0 if len(rz) else 0.0
    return {
        "route_z": [round(float(v), 4) for v in rz],
        "route_up": [[round(float(c), 5) for c in row] for row in rup],
        "elevation": {
            "mode": "local_tangent_blend",
            "sigma_m": float(sigma_m),
            "eps_m2": float(eps_m2),
            "plane_abc_fallback": [round(float(v), 6) for v in plane],
            "max_residual_mm": round(max_res_mm, 3),
        },
    }


class ClipMap:
    """Static world-aligned map plus residual traffic layers and actor clock."""

    def __init__(self, meta: dict, flags: np.ndarray, grid: np.ndarray,
                 words: np.ndarray, path: Optional[Path] = None):
        self.meta = meta
        self.path = path
        self.id = meta["id"]
        self.depth = int(meta["depth"])
        self.resolution = float(meta.get("resolution", RES))
        self.origin = np.asarray(meta["origin"], dtype=np.int64)
        self.shape = tuple(int(v) for v in meta["shape"])
        nx, ny = self.shape
        self.flags = flags.reshape(nx, ny)
        self.grid = grid.reshape(nx, ny, self.depth)
        self.words = words
        self.offsets = np.asarray(meta["offsets"], dtype=np.int64)
        self.route = np.asarray(meta["route"], dtype=np.float64)
        self.yaw = np.asarray(meta["yaw"], dtype=np.float64)
        n_kf = len(self.route)
        self.route_z = np.asarray(meta.get("route_z", meta.get("z", np.zeros(n_kf))), dtype=np.float64)
        self.z = self.route_z
        default_up = np.zeros((n_kf, 3), dtype=np.float64)
        default_up[:, 2] = 1.0
        self.route_up = np.asarray(meta.get("route_up", default_up), dtype=np.float64)
        self.pitch = np.asarray(meta.get("pitch", np.zeros(n_kf)), dtype=np.float64)
        self.roll = np.asarray(meta.get("roll", np.zeros(n_kf)), dtype=np.float64)
        self.elevation = meta.get("elevation") or {}
        self.period = (n_kf - 1) * TICKS_PER_FRAME
        self.edges = self._outline()
        self.timeline = actor_timeline(meta, self)

    def road_z(self, x, y):
        """Evaluate non-planar TRUE-Z road elevation z_road(x, y) in frame-0 coordinates."""
        return eval_z_road(self.meta, x, y)

    def road_z_and_normal(self, x, y):
        """Evaluate non-planar TRUE-Z road elevation and unit road surface normal."""
        return eval_z_road_and_normal(self.meta, x, y)

    def lift_z(self, x, y, z_rel):
        """Lift road-relative occupancy height z_rel to true 3D scene elevation."""
        return self.road_z(x, y) + np.asarray(z_rel, dtype=np.float64)

    # -- map geometry -------------------------------------------------
    def _outline(self) -> np.ndarray:
        """Boundary segments of the covered static footprint in scene metres."""
        nx, ny = self.shape
        ox, oy = int(self.origin[0]), int(self.origin[1])
        covered = self.flags > 0

        def cov(i, j):
            return 0 <= i < nx and 0 <= j < ny and bool(covered[i, j])

        edges = []
        for vertical in (True, False):
            rows, cols = (nx, ny) if vertical else (ny, nx)
            for i in range(rows + 1):
                start = -1
                for j in range(cols + 1):
                    edge = (cov(i - 1, j) != cov(i, j)) if vertical else (
                        cov(j, i - 1) != cov(j, i))
                    if edge and start < 0:
                        start = j
                    if not edge and start >= 0:
                        mid = (start + j) / 2.0
                        r = (j - start) * 0.2
                        if vertical:
                            edges.append(((i + ox) * RES, (mid + oy) * RES,
                                          0.0, r))
                        else:
                            edges.append(((mid + ox) * RES, (i + oy) * RES,
                                          r, 0.0))
                        start = -1
        return np.asarray(edges, dtype=np.float64).reshape(-1, 4)

    def column(self, x: float, y: float) -> int:
        """Linear static-map column index for a scene position, or -1."""
        i = int(math.floor(x * 2.5)) - int(self.origin[0])
        j = int(math.floor(y * 2.5)) - int(self.origin[1])
        if i < 0 or j < 0 or i >= self.shape[0] or j >= self.shape[1]:
            return -1
        return i * self.shape[1] + j

    def clearance(self, x: float, y: float, yaw: float,
                  length: float = 4.5, width: float = 1.8) -> float:
        h = self.column(x, y)
        if h < 0 or self.flags.reshape(-1)[h] == 0:
            return 0.0
        if len(self.edges) == 0:
            return float("inf")
        c, s = math.cos(yaw), math.sin(yaw)
        ac, as_ = abs(c), abs(s)
        L, W = length / 2.0, width / 2.0
        rx, ry = ac * L + as_ * W, as_ * L + ac * W
        e = self.edges
        dx, dy = e[:, 0] - x, e[:, 1] - y
        hx, hy = e[:, 2], e[:, 3]
        gaps = np.maximum.reduce([
            np.abs(dx) - hx - rx,
            np.abs(dy) - hy - ry,
            np.abs(c * dx + s * dy) - L - ac * hx - as_ * hy,
            np.abs(c * dy - s * dx) - W - as_ * hx - ac * hy,
        ])
        if np.any(gaps <= 1e-8):
            return 0.0
        return float(gaps.min())

    def layer(self, k: int, remove: bool = False) -> np.ndarray:
        """Residual per-frame traffic layer (dense ego-compatible 3-D grid)."""
        out = np.full((SIZE, SIZE, self.depth), FREE, dtype=np.uint8)
        a, b = int(self.offsets[k]), int(self.offsets[k + 1])
        words = self.words[a:b]
        if remove:
            words = words[(words & 0x1000000) == 0]
        if len(words):
            idx = (words.astype(np.int64) & 0xffffff) >> 5
            z = idx % self.depth
            cell = idx // self.depth
            valid = (cell >= 0) & (cell < CELLS) & (z >= 0) & (z < self.depth)
            out.reshape(CELLS, self.depth)[cell[valid], z[valid]] = (
                words[valid] & 31).astype(np.uint8)
        return out

    def combined(self, k: int, layer: np.ndarray) -> np.ndarray:
        """Overlay observed static map (flags == 1) onto a residual layer."""
        out = np.array(layer, dtype=np.uint8, copy=True)
        if out.ndim != 3:
            out = out.reshape(SIZE, SIZE, self.depth)
        x, y = self.route[k]
        c, s = math.cos(self.yaw[k]), math.sin(self.yaw[k])
        row = np.floor((x + c * AXIS[:, None] - s * AXIS[None, :]) * 2.5).astype(int) - int(self.origin[0])
        col = np.floor((y + s * AXIS[:, None] + c * AXIS[None, :]) * 2.5).astype(int) - int(self.origin[1])
        nx, ny = self.shape
        valid = (row >= 0) & (row < nx) & (col >= 0) & (col < ny)
        if not np.any(valid):
            return out
        rr = row[valid]
        cc = col[valid]
        h = self.flags[rr, cc] == 1
        if not np.any(h):
            return out
        # Build a dense valid mask for vectorized per-z assignment.
        mask = np.zeros((SIZE, SIZE), dtype=bool)
        mask[valid] = h
        rows = np.zeros((SIZE, SIZE), dtype=np.int64)
        cols = np.zeros((SIZE, SIZE), dtype=np.int64)
        rows[valid] = rr
        cols[valid] = cc
        for z in range(self.depth):
            dest = out[:, :, z]
            use = mask & (dest == FREE)
            if use.any():
                dest[use] = self.grid[rows[use], cols[use], z]
        return out

    def render(self, state, layer: np.ndarray, live: Optional[np.ndarray] = None):
        """Sample map + residual layer + live overlay at a driven ego pose.

        ``state`` is ``(tick, x, y, yaw)`` in scene coordinates.  Returns
        ``(out_sparse, info)`` where ``out_sparse`` is an ``(N, 4)`` array of
        ``[i, j, z, label]`` identical to the browser renderer's sparse list.
        """
        n, x, y, yaw = state
        k = min(int(math.floor(n / TICKS_PER_FRAME)), len(self.route) - 1)
        dx, dy, a = local_pose(self.meta, k, x, y, yaw)
        nx, ny = self.shape
        ox, oy = int(self.origin[0]), int(self.origin[1])
        c, s = math.cos(yaw), math.sin(yaw)
        ca, sa = math.cos(a), math.sin(a)
        wx = x + c * AXIS[:, None] - s * AXIS[None, :]
        wy = y + s * AXIS[:, None] + c * AXIS[None, :]
        row = np.floor(wx * 2.5).astype(int) - ox
        col = np.floor(wy * 2.5).astype(int) - oy
        in_map = (row >= 0) & (row < nx) & (col >= 0) & (col < ny)
        mapped = np.zeros((SIZE, SIZE), dtype=bool)
        if in_map.any():
            mapped[in_map] = self.flags[row[in_map], col[in_map]] > 0
        u = dx + ca * AXIS[:, None] - sa * AXIS[None, :]
        v = dy + sa * AXIS[:, None] + ca * AXIS[None, :]
        r = np.floor((u + RANGE) / RES).astype(int)
        q = np.floor((v + RANGE) / RES).astype(int)
        src = (r >= 0) & (r < SIZE) & (q >= 0) & (q < SIZE)
        known = int(np.count_nonzero(mapped | src))
        raw = int(np.count_nonzero(src))
        outside = ~src & ~mapped
        live_arr = None
        if live is not None:
            live_arr = np.asarray(live, dtype=np.uint8).reshape(
                SIZE, SIZE, self.depth)
        # Pre-gather layer/static values on valid cells only.
        src_r = np.clip(r, 0, SIZE - 1)
        src_q = np.clip(q, 0, SIZE - 1)
        map_r = np.clip(row, 0, nx - 1)
        map_c = np.clip(col, 0, ny - 1)
        rows = []
        for z in range(self.depth):
            label = np.full((SIZE, SIZE), FREE, dtype=np.uint8)
            if src.any():
                label[src] = layer[src_r[src], src_q[src], z]
            if live_arr is not None:
                nonzero = live_arr[:, :, z] != 0
                label[nonzero] = live_arr[:, :, z][nonzero]
            use_bg = (label == FREE) & (mapped | ~src)
            if use_bg.any():
                label[use_bg] = self.grid[map_r[use_bg], map_c[use_bg], z]
            # Valid voxels: not free, not outside the sampled support, and
            # never the outside-coverage band marker.
            label[outside] = FREE
            ii, jj = np.nonzero(label != FREE)
            if len(ii):
                rows.append(np.column_stack([ii, jj,
                                              np.full(len(ii), z, dtype=np.int64),
                                              label[ii, jj].astype(np.int64)]))
        # Outside cells are represented by the single band marker (z=0, 18).
        oi, oj = np.nonzero(outside)
        if len(oi):
            rows.append(np.column_stack([oi, oj, np.zeros(len(oi), dtype=np.int64),
                                         np.full(len(oi), 18, dtype=np.int64)]))
        if rows:
            out = np.vstack(rows)
            order = np.lexsort((out[:, 2], out[:, 1], out[:, 0]))
            out = out[order]
        else:
            out = np.zeros((0, 4), dtype=np.int64)
        return out, dict(known=known, raw=raw)

    def render_grid(self, state, layer: np.ndarray,
                    live: Optional[np.ndarray] = None) -> np.ndarray:
        """Dense ego-frame occupancy sample matching :meth:`render` labels."""
        sparse, _ = self.render(state, layer, live)
        out = np.full((SIZE, SIZE, self.depth), FREE, dtype=np.uint8)
        if len(sparse):
            ok = sparse[:, 3] != 18
            s = sparse[ok]
            out[s[:, 0], s[:, 1], s[:, 2]] = s[:, 3].astype(np.uint8)
        return out

    def render_occ(self, state, layer: np.ndarray, live=None,
                   depth: int = 16) -> np.ndarray:
        """Dense occupancy observation with padding layers filled with free."""
        if layer.shape != (SIZE, SIZE, self.depth) or (
                live is not None and live.shape != layer.shape):
            raise ValueError("Mismatched traffic grid dimensions")
        try:
            from .clip_dense import sample
        except ImportError:
            grid = self.render_grid(state, layer, live)
        else:
            k = min(int(state[0] // TICKS_PER_FRAME), len(self.route) - 1)
            pose = tuple(float(v) for v in state[1:4])
            grid = sample(self.grid, self.flags, self.origin, layer, live, AXIS,
                          pose, tuple(local_pose(self.meta, k, *pose)))
        if depth == grid.shape[2]:
            return grid
        out = np.full((SIZE, SIZE, depth), FREE, dtype=np.uint8)
        n = min(depth, grid.shape[2])
        out[:, :, :n] = grid[:, :, :n]
        return out


def _propose_bridge(pair, ticks, meta, map_obj):
    a, b, n, m = pair["a"], pair["b"], pair["n"], pair["m"]
    x, y, h, dx, dy, dh = (pair[k] for k in ("x", "y", "h", "dx", "dy", "dh"))
    first = ticks[n].get(a["id"])
    if first is None:
        return None
    pending = []
    keyframe = None
    for t in range(n + 1, m):
        f = t - n
        actor = first.copy_with(
            [x + f * dx, y + f * dy, h + f * dh, first.box[3], first.box[4]],
            heading=math.atan2(dy, dx) if math.hypot(dx, dy) >= 0.02 else None,
            kind="bridge", linked=True)
        pending.append(actor)
        if t % 10 == 0:
            keyframe = actor
        if not _clear_tick(t, actor, keyframe, ticks, meta, map_obj):
            return None
    return dict(a=a, b=b, n=n, m=m, first=first, pending=pending)


def _clear_tick(t: int, actor: TimelineActor, at_keyframe, ticks, meta, map_obj) -> bool:
    x, y, yaw, length, width = actor.box
    if map_obj is not None:
        if map_obj.clearance(x, y, yaw, length, width) <= 0:
            return False
        k = math.floor(t / 10)
        grid = map_obj.combined(k, map_obj.layer(k))
        if at_keyframe is not None and at_keyframe.label == 7:
            residual = map_obj.layer(k)
            if reclaim(residual, meta, k, at_keyframe):
                grid = map_obj.combined(k, residual)
                at_keyframe.reclaimed = True
        if footprint(grid, local_pose(meta, k, x, y, yaw), width, length,
                     map_obj, k)["contact"]:
            return False
    for other in ticks[t].values():
        if overlaps(other.box, actor.box):
            return False
    return True


def _connect_bridge(plan, ticks):
    a, b, n, m = plan["a"], plan["b"], plan["n"], plan["m"]
    first, pending = plan["first"], plan["pending"]
    first.linked = True
    for i, actor in enumerate(pending):
        ticks[n + i + 1][a["id"]] = actor
    if a is not b:
        actor_b = ticks[m].get(b["id"])
        if actor_b is not None:
            actor_b.prior_id = a["id"]


def actor_timeline(meta: dict, map_obj: Optional[ClipMap] = None):
    """Compile recorded actor tracks to 20 Hz actor boxes/bodies.

    Mirrors ``actorTimeline`` and ``completeTracks`` in the browser runtime,
    including short-gap interpolation and endpoint extension.
    """
    step = int(meta["actorStep"])
    if step not in (2, 10):
        raise ValueError("Invalid actor clock")
    ticks = [dict() for _ in range(TICKS_PER_FRAME * (len(meta["route"]) - 1) + 1)]
    ids = set()
    for actor in meta.get("actors", []):
        aid, size, path, label = (actor["id"], actor["size"],
                                  actor["path"], actor["label"])
        if (aid in ids or not isinstance(aid, int) or aid < 0 or not path
                or not (0 < size[0] <= 50 and 0 < size[1] <= 20)
                or label not in (2, 3, 4, 5, 6, 7, 9, 10)):
            raise ValueError("Invalid actor")
        ids.add(aid)
        body = _actor_body(actor)
        last = -1
        for i, sample in enumerate(path):
            n, x, y, a = sample
            if (not isinstance(n, int) or n <= last or n < 0 or n >= len(ticks)
                    or not all(math.isfinite(v) for v in (x, y, a))):
                raise ValueError("Invalid actor sample")
            last = n
            nxt = path[i + 1] if i + 1 < len(path) else sample
            nx_, u, v, b = nxt
            ddx, ddy = u - x, v - y
            dda = math.atan2(math.sin(b - a), math.cos(b - a))
            distance = math.hypot(ddx, ddy)
            linked = (nx_ - n == step and distance <= 2.5 * step)
            heading = (math.atan2(ddy, ddx)
                       if linked and distance >= 0.02 * step else None)
            for j in range(step if linked else 1):
                f = j / step
                box = np.array([x + ddx * f, y + ddy * f, a + dda * f,
                                float(size[0]), float(size[1])], dtype=np.float64)
                ticks[n + j][aid] = TimelineActor(
                    id=aid, label=int(label), body=body, box=box,
                    heading=heading, linked=linked)
    if map_obj is not None:
        _complete_tracks(meta, ticks, map_obj)
    return ticks


def _complete_tracks(meta, ticks, map_obj):
    step = int(meta["actorStep"])
    actors = meta.get("actors", [])

    def propose(pair):
        return _propose_bridge(pair, ticks, meta, map_obj)

    # Within-track gaps first, in path order.
    for actor in actors:
        path = actor["path"]
        for i in range(1, len(path)):
            if path[i][0] - path[i - 1][0] == step:
                continue
            pair = _bridge(actor, actor, i - 1, i, step)
            if pair is not None:
                plan = propose(pair)
                if plan is not None:
                    _connect_bridge(plan, ticks)

    # Cross-fragment ID handoffs on native 10 Hz Waymo tracks only.
    controlled = {w["track"] for w in meta.get("windows", [])}
    if step == 2:
        ends, starts, pairs = {}, {}, []
        for a in actors:
            if a["id"] in controlled:
                continue
            for b in actors:
                if a is b or b["id"] in controlled:
                    continue
                pair = _bridge(a, b, len(a["path"]) - 1, 0, step)
                if pair is None:
                    continue
                plan = propose(pair)
                if plan is None:
                    continue
                pairs.append(plan)
                ends[id(a)] = ends.get(id(a), 0) + 1
                starts[id(b)] = starts.get(id(b), 0) + 1
        for pair in pairs:
            if ends.get(id(pair["a"])) != 1 or starts.get(id(pair["b"])) != 1:
                continue
            n0 = pair["n"]
            clash = False
            for other in pairs:
                if other is pair:
                    continue
                offset = n0 - other["n"]
                for i, actor in enumerate(pair["pending"]):
                    idx = i + offset
                    if 0 <= idx < len(other["pending"]):
                        if overlaps(actor.box, other["pending"][idx].box):
                            clash = True
                            break
                if clash:
                    break
            if not clash:
                _connect_bridge(pair, ticks)

    # Endpoint extension by at most 10 ticks when motion is stable.
    for actor in actors:
        for edge in (-1, 1):
            source_map = ends if edge == 1 and step == 2 else None
            if edge == 1 and step == 2 and id(actor) in ends:
                continue
            if edge == -1 and step == 2 and id(actor) in starts:
                continue
            n, x, y, h = actor["path"][-1 if edge == 1 else 0]
            if n + edge < 0 or n + edge >= len(ticks):
                continue
            motion = _endpoint_motion(actor["path"], edge, step)
            if motion is None or math.hypot(*motion) > (0.15 if actor["label"] == 7 else 0.8):
                continue
            dx, dy = motion
            source_actor = ticks[n].get(actor["id"])
            if source_actor is None:
                continue
            for j in range(1, EXTENSION_TICKS + 1):
                t = n + edge * j
                if t < 0 or t >= len(ticks):
                    break
                nxt = source_actor.copy_with(
                    [x + dx * edge * j, y + dy * edge * j, h,
                     source_actor.box[3], source_actor.box[4]],
                    heading=math.atan2(dy, dx) if math.hypot(dx, dy) >= 0.02 else None,
                    kind="extension", linked=True)
                if not _clear_tick(t, nxt, None, ticks, meta, map_obj):
                    break
                ticks[t][actor["id"]] = nxt
                prev = ticks[t - 1 if edge == 1 else t].get(actor["id"])
                if prev is not None:
                    prev.linked = True


def footprint(grid: np.ndarray, pose, width: float = 1.8,
              length: float = 4.5, map_obj: Optional[ClipMap] = None,
              k: Optional[int] = None) -> dict:
    """Road fraction and static/traffic contact for one oriented footprint.

    Matches the browser ``footprint`` helper exactly: ``pose`` is in the route
    frame of frame ``k``; cells inside the 200x200 frame read ``grid`` while
    cells outside it query the observed static map (flags == 1 only).
    """
    x, y, yaw = pose[:3]
    c, s = math.cos(yaw), math.sin(yaw)
    nx, ny = int(math.ceil(length / RES)), int(math.ceil(width / RES))
    paved = blocked = 0
    for i in range(nx):
        u = ((i + 0.5) / nx - 0.5) * length
        for j in range(ny):
            v = ((j + 0.5) / ny - 0.5) * width
            px = x + c * u - s * v
            py = y + s * u + c * v
            r = math.floor(100 + px * 2.5)
            q = math.floor(100 + py * 2.5)
            if 0 <= r < SIZE and 0 <= q < SIZE:
                col = grid[r, q]
            else:
                if map_obj is None or k is None:
                    continue
                gx, gy = map_obj.route[k]
                ca, sa = math.cos(map_obj.yaw[k]), math.sin(map_obj.yaw[k])
                h = map_obj.column(gx + ca * px - sa * py,
                                   gy + sa * px + ca * py)
                if h < 0 or map_obj.flags.reshape(-1)[h] != 1:
                    continue
                flat = map_obj.grid.reshape(-1, map_obj.depth)
                col = flat[h]
            road = bool(np.any((col[:7] == 11) | (col[:7] == 12)))
            hit = False
            for z in range(2, min(7, col.shape[0])):
                label = int(col[z])
                if label < 11 or label == 15 or label == 16:
                    hit = True
                    break
            if road:
                paved += 1
            if hit:
                blocked += 1
    return {"contact": blocked > 0.1 * nx * ny, "road": paved / (nx * ny)}


def edited_layer(level, k: int, agents: Optional[Iterable] = None) -> np.ndarray:
    """Residual traffic layer with controlled actor body edits (timeline maps)."""
    map_obj = level["map"] if isinstance(level, dict) else level.map
    meta = level["meta"] if isinstance(level, dict) else level.meta
    if map_obj is None:
        return np.full((SIZE, SIZE, 12), FREE, dtype=np.uint8)
    if level.get("repeat") if isinstance(level, dict) else getattr(level, "repeat", False):
        return np.full((SIZE, SIZE, map_obj.depth), FREE, dtype=np.uint8)
    grid = map_obj.layer(k)
    tick = k * TICKS_PER_FRAME
    actors = map_obj.timeline[tick] if tick < len(map_obj.timeline) else {}
    for actor in actors.values():
        if actor.reclaimed:
            reclaim(grid, meta, k, actor)
    return grid


def window_duration(w: dict) -> int:
    if "intervals" in w:
        return int(w["intervals"])
    return len(w.get("patches", ()))


def recorded_box(meta, timeline, k: int, w: dict):
    """Recorded box of an intervention track at frame keyframe ``k``."""
    tick = k * TICKS_PER_FRAME
    if tick < 0 or tick >= len(timeline):
        return None
    actor = timeline[tick].get(w["track"])
    return None if actor is None else actor.box


@dataclass
class TrafficAgent:
    """Controlled actor state: intervention window ``w`` + pose."""
    w: dict
    pose: np.ndarray                 # [x, y, yaw, speed]
    previous: Optional[np.ndarray] = None


class TrafficFrame:
    """20 Hz-per-frame traffic query used by physics and rendering."""

    def __init__(self, level, k: int, agents: Optional[Iterable] = None):
        self.level = level
        self.map = level["map"] if isinstance(level, dict) else level.map
        self.meta = level["meta"] if isinstance(level, dict) else level.meta
        self.k = int(k)
        self.agents = list(agents or [])
        grid = edited_layer(level, k, self.agents)
        self.background = grid
        self.physics = (self.map.combined(k, grid) if self.map is not None
                        else grid)
        self._tick = None
        self._active = []

    def sample(self, x: float, y: float, yaw: float,
               width: float = 1.8, length: float = 4.5) -> dict:
        pose = local_pose(self.meta, self.k, x, y, yaw)
        return footprint(self.physics, pose, width, length, self.map, self.k)

    def replay(self, tick: int):
        if self._tick != tick:
            self._tick = tick
            controlled = {a.w.get("track") for a in self.agents}
            actors = (self.map.timeline[tick]
                      if self.map is not None and 0 <= tick < len(self.map.timeline)
                      else {})
            self._active = [a for a in actors.values() if a.id not in controlled]
        return self._active

    def boxes(self, t: float, previous: bool = False):
        boxes = []
        tick = self.k * TICKS_PER_FRAME + int(math.floor(t * TICKS_PER_FRAME + 0.5))
        for actor in self.replay(tick):
            if previous:
                prior_id = actor.prior_id if actor.prior_id is not None else actor.id
                prior = (self.map.timeline[tick - 1].get(prior_id)
                         if self.map is not None and tick - 1 >= 0 else None)
                # Preserve the same ID order as the end-of-interval boxes;
                # a new/unlinked actor has no swept predecessor.
                boxes.append(prior.box if (prior is not None and prior.linked)
                             else None)
            else:
                boxes.append(actor.box)
        for agent in self.agents:
            pose = (agent.previous if (previous and agent.previous is not None)
                    else agent.pose)
            w = agent.w
            # Window size is [width, length]; box order is [x, y, yaw, L, W].
            boxes.append(np.array([pose[0], pose[1], pose[2],
                                   float(w["size"][1]), float(w["size"][0])],
                                  dtype=np.float64))
        return boxes

    def overlay(self, pose):
        """Live actor bodies projected into the ego frame (zeros outside)."""
        n, x, y, yaw = pose
        actors = self.replay(int(n)) if self.map is not None else []
        if not actors and not self.agents:
            return None
        live = np.zeros((SIZE, SIZE, self.map.depth if self.map is not None else 12),
                        dtype=np.uint8)
        c, s = math.cos(yaw), math.sin(yaw)
        def draw(box, body, label):
            dx, dy = box[0] - x, box[1] - y
            stamp_body(live, [c * dx + s * dy, c * dy - s * dx, box[2] - yaw],
                       body, label)
        for actor in actors:
            draw(actor.box, actor.body, actor.label)
        for agent in self.agents:
            w = agent.w
            draw(agent.pose, w.get("body"), int(w.get("label", 4)))
        return live

    def render(self, t: float):
        """Dense layered residual/traffic grid (visual parity helper)."""
        grid = self.background.copy()
        if not self.agents:
            return grid
        # Timeline maps render the actors through overlay; only legacy maps
        # stamp into the background.  Keep the same convention as JS.
        if self.map is None:
            for agent in self.agents:
                stamp_body(grid, local_pose(self.meta, self.k, *agent.pose[:3]),
                           agent.w.get("body"), int(agent.w.get("label", 4)))
        return grid


def load_clip_map(path) -> ClipMap:
    """Load and validate a gzip-compressed ``.wmap`` asset."""
    path = Path(path)
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if len(raw) < 4:
        raise ValueError("Invalid map package")
    (head_len,) = struct.unpack_from("<I", raw, 0)
    if head_len + 4 > len(raw):
        raise ValueError("Invalid map package")
    meta = json.loads(raw[4:4 + head_len].decode("utf-8"))
    depth = int(meta["depth"])
    shape = meta["shape"]
    nx, ny = int(shape[0]), int(shape[1])
    size = nx * ny
    start = 4 + head_len
    offsets = meta["offsets"]
    if (int(meta.get("version", 0)) != 3
            or meta.get("resolution") != 0.4
            or not (0 < nx <= 2048 and 0 < ny <= 2048)
            or len(meta["route"]) != len(meta["yaw"])
            or len(offsets) != len(meta["route"]) + 1
            or offsets[0] != 0
            or any(not isinstance(v, int) or v < offsets[i - 1]
                   for i, v in enumerate(offsets) if i > 0)
            or start + size * (depth + 1) + 4 * offsets[-1] != len(raw)):
        raise ValueError("Invalid map package")
    flags = np.frombuffer(raw, dtype=np.uint8, count=size,
                          offset=start).copy()
    grid = np.frombuffer(raw, dtype=np.uint8, count=size * depth,
                         offset=start + size).copy()
    words = np.frombuffer(raw, dtype="<u4", count=int(offsets[-1]),
                          offset=start + size * (depth + 1)).astype(np.uint32).copy()
    return ClipMap(meta, flags, grid, words, path=path)


def level_from_map(map_obj: ClipMap) -> dict:
    """Small level dictionary compatible with browser-style helper calls."""
    return dict(meta=map_obj.meta, map=map_obj, timeline=map_obj.timeline,
                route=map_obj.route, yaw=map_obj.yaw)


def _quat_to_rot(q) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


# Canonical nuScenes 6-camera ego-frame extrinsics and 1600x900 pinhole intrinsics.
NUSCENES_DEFAULT_CAMERAS = (
    dict(name="CAM_FRONT", t=(1.7008, 0.0159, 1.5110), q=(0.499802, -0.503032, 0.499780, -0.497371), fx=1266.4, fy=1266.4, cx=816.3, cy=491.5),
    dict(name="CAM_FRONT_LEFT", t=(1.5239, 0.4946, 1.5093), q=(0.675727, -0.673627, 0.212140, -0.211228), fx=1272.6, fy=1272.6, cx=826.6, cy=479.8),
    dict(name="CAM_FRONT_RIGHT", t=(1.5508, -0.4934, 1.4957), q=(0.206035, -0.202694, 0.682451, -0.671361), fx=1260.8, fy=1260.8, cx=808.0, cy=495.3),
    dict(name="CAM_BACK", t=(0.0283, 0.0035, 1.5791), q=(0.503787, -0.497402, -0.494185, 0.504550), fx=809.2, fy=809.2, cx=829.2, cy=481.8),
    dict(name="CAM_BACK_LEFT", t=(1.0357, 0.4848, 1.5910), q=(0.692419, -0.703162, -0.116483, 0.112033), fx=1256.7, fy=1256.7, cx=792.1, cy=492.8),
    dict(name="CAM_BACK_RIGHT", t=(1.0149, -0.4806, 1.5624), q=(0.122810, -0.132401, -0.700431, 0.690496), fx=1259.5, fy=1259.5, cx=807.3, cy=501.2),
)


class SixCamVisibility:
    """Online 6-camera Z-buffer visibility masking operator V(X) in the ego frame.

    Precomputes the static ego-frame projection table once at initialization.
    At runtime, projects occupied voxels into each camera's depth buffer and
    marks voxels with depth <= zbuf + tol in any camera as visible, dynamically
    culling regions occluded by static geometry or counterfactually moved actors.
    """

    def __init__(self, cameras=NUSCENES_DEFAULT_CAMERAS, depth: int = 16,
                 downscale: int = 8, tol: float = 0.6,
                 image_size=(1600, 900)):
        self.depth = int(depth)
        self.downscale = int(downscale)
        self.tol = np.float32(tol)
        self.w = int(image_size[0]) // self.downscale
        self.h = int(image_size[1]) // self.downscale
        self.n_pix = self.w * self.h

        z_lo = -1.0 if self.depth == 16 else -0.8
        zs = (np.arange(self.depth, dtype=np.float64) + 0.5) * RES + z_lo
        gx, gy, gz = np.meshgrid(AXIS, AXIS, zs, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

        self._vox_idx = []
        self._pix_idx = []
        self._depths = []
        for cam in cameras:
            t = np.asarray(cam["t"], dtype=np.float64)
            R = np.asarray(cam["R"], dtype=np.float64) if "R" in cam else _quat_to_rot(cam["q"])
            pc = (pts - t) @ R
            d = pc[:, 2]
            in_front = d > 0.2
            safe_d = np.where(in_front, d, 1.0)
            u = (cam["fx"] * pc[:, 0] / safe_d + cam["cx"]) / self.downscale
            v = (cam["fy"] * pc[:, 1] / safe_d + cam["cy"]) / self.downscale
            ui = np.floor(u).astype(np.int32)
            vi = np.floor(v).astype(np.int32)
            ok = in_front & (ui >= 0) & (ui < self.w) & (vi >= 0) & (vi < self.h)
            self._vox_idx.append(np.nonzero(ok)[0].astype(np.int32))
            self._pix_idx.append((vi[ok] * self.w + ui[ok]).astype(np.int32))
            self._depths.append(d[ok].astype(np.float32))

    def mask(self, grid: np.ndarray) -> np.ndarray:
        """Return boolean visibility mask of shape ``(200, 200, depth)``."""
        occ = grid.ravel() < FREE
        vis = np.zeros(occ.shape[0], dtype=bool)
        for vidx, pidx, depth in zip(self._vox_idx, self._pix_idx, self._depths):
            zbuf = np.full(self.n_pix, np.inf, dtype=np.float32)
            is_occ = occ[vidx]
            if np.any(is_occ):
                np.minimum.at(zbuf, pidx[is_occ], depth[is_occ])
                # 3x3 min-filter closes sub-pixel cracks between adjacent 0.4 m voxel centers
                zb2 = zbuf.reshape(self.h, self.w)
                pad = np.pad(zb2, 1, mode="edge")
                zb_min = np.minimum.reduce([
                    pad[dy:dy + self.h, dx:dx + self.w]
                    for dy in (0, 1, 2) for dx in (0, 1, 2)
                ])
                zbuf = zb_min.ravel()
            vis[vidx] |= depth <= (zbuf[pidx] + self.tol)
        return vis.reshape(SIZE, SIZE, self.depth)

    def __call__(self, grid: np.ndarray, fill_value: int = FREE):
        """Return ``(masked_grid, vis_mask)`` with occluded voxels set to ``fill_value``."""
        vis = self.mask(grid)
        out = np.where(vis, grid, np.uint8(fill_value))
        return out, vis
