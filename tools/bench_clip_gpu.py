"""Measure resident CUDA sampling of static, residual and live occupancy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from worldocc.simulator.clip_map import AXIS, TrafficFrame, level_from_map, load_clip_map, local_pose


def inputs(m, k, x, y, yaw):
    state = (k*10, x, y, yaw)
    frame = TrafficFrame(level_from_map(m), k)
    layer = frame.render(0.)
    live = frame.overlay(state)
    grid = m.render_grid(state, layer, live)
    if live is None:
        live = np.zeros_like(layer)
    axis = torch.as_tensor(AXIS, device='cuda')
    args = [torch.as_tensor(a, device='cuda') for a in (m.grid, m.flags, layer, live)]
    return grid, (*args, axis, m.origin.tolist(), (x, y, yaw), local_pose(m.meta, k, x, y, yaw))


def sample(grid, flags, layer, live, axis, origin, pose, relative):
    x, y, yaw = pose
    dx, dy, a = relative
    c, s, ca, sa = math.cos(yaw), math.sin(yaw), math.cos(a), math.sin(a)
    u, v = axis[:, None], axis[None, :]
    i = ((x + c*u - s*v)*2.5).floor().long() - origin[0]
    j = ((y + s*u + c*v)*2.5).floor().long() - origin[1]
    h, w = flags.shape
    r, q = i.clamp(0, h-1), j.clamp(0, w-1)
    valid = (i >= 0) & (j >= 0) & (i < h) & (j < w) & (flags[r, q] > 0)
    a1 = ((dx + ca*u - sa*v + 40.)/.4).floor().long()
    a2 = ((dy + sa*u + ca*v + 40.)/.4).floor().long()
    src = (a1 >= 0) & (a2 >= 0) & (a1 < 200) & (a2 < 200)
    obj = torch.where(src[..., None], layer[a1.clamp(0,199), a2.clamp(0,199)], 17)
    obj = torch.where((live != 0) & (valid | src)[..., None], live, obj)
    return torch.where(valid[..., None] & (obj == 17), grid[r, q], obj)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--n-scenes', type=int, default=10)
    p.add_argument('--iterations', type=int, default=100)
    args = p.parse_args()
    rows = []
    for path in sorted(args.clip_root.glob('scene-*.wmap'))[:args.n_scenes]:
        m = load_clip_map(path)
        for k, shift in [(0, 0.), (len(m.route)//2, .7), (len(m.route)-1, 3.14)]:
            ref, data = inputs(m, k, m.route[k,0]+shift, m.route[k,1], m.yaw[k]+shift)
            np.testing.assert_array_equal(ref, sample(*data).cpu().numpy())
            for _ in range(20):
                sample(*data)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start.record()
            for _ in range(args.iterations):
                sample(*data)
            end.record()
            end.synchronize()
            rows.append(dict(scene=m.id, frame=k, shift=shift, ms=start.elapsed_time(end)/args.iterations))
    if len(rows) != args.n_scenes*3:
        raise ValueError('Insufficient maps')
    ms = np.mean([row['ms'] for row in rows])
    info = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                iterations=args.iterations, ms=ms, fps=1000/ms, poses=rows)
    print(info['device'], ms, info['fps'])
    args.out.write_text(json.dumps(info, indent=2)+'\n')


if __name__ == '__main__':
    main()
