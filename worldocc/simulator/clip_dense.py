"""Direct dense map sampling for Bench. Integer cell selection matches ClipMap.render."""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def sample(grid, flags, origin, layer, live, axis, pose, relative):
    n, depth = len(axis), grid.shape[2]
    out = np.full((n, n, depth), 17, np.uint8)
    x, y, yaw = pose
    dx, dy, a = relative
    c, s, ca, sa = math.cos(yaw), math.sin(yaw), math.cos(a), math.sin(a)
    for i in range(n):
        for j in range(n):
            u, v = axis[i], axis[j]
            r = math.floor((x + c*u - s*v) * 2.5) - origin[0]
            q = math.floor((y + s*u + c*v) * 2.5) - origin[1]
            mapped = 0 <= r < grid.shape[0] and 0 <= q < grid.shape[1] and flags[r, q] > 0
            a1 = math.floor((dx + ca*u - sa*v + 40.) / .4)
            a2 = math.floor((dy + sa*u + ca*v + 40.) / .4)
            src = 0 <= a1 < n and 0 <= a2 < n
            if not (src or mapped):
                continue
            for z in range(depth):
                label = layer[a1, a2, z] if src else 17
                if live is not None and live[i, j, z] != 0:
                    label = live[i, j, z]
                if label == 17 and mapped:
                    label = grid[r, q, z]
                out[i, j, z] = label
    return out
