"""Measure clip observation generation and closed-loop decision throughput."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from worldocc.simulator.clip_env import WorldOccBenchEnv
from worldocc.simulator.traj_controller import GtReplayPlanner


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--clip-root', type=Path, required=True)
    ap.add_argument('--n-scenes', type=int, default=10)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    paths = sorted(args.clip_root.glob('scene-*.wmap'))[:args.n_scenes]
    if len(paths) != args.n_scenes or not paths:
        ap.error('Provide enough scene maps')
    env = WorldOccBenchEnv(iter(dict(clip_map_path=p) for p in [paths[0]] + paths))
    planner = GtReplayPlanner(env)
    rows = []
    for idx, p in enumerate([paths[0]] + paths):
        env.reset()
        w = env.world
        m = w._clip_map
        states = []
        start = perf_counter()
        while not w.done:
            env.step(planner.plan())
            states.append((w._actual_tick, *w._ego_world))
        elapsed = perf_counter() - start
        # Checked outside the timed region. Include a rotated pose and a shifted pose.
        for tick, x, y, yaw in states[:1] + states[-1:]:
            for offset in [0., .7, 3.14]:
                state = (tick, x + offset, y - offset, yaw + offset)
                f = w._frame(tick // 10)
                layer = f.render(tick % 10 / 10.)
                live = f.overlay(state)
                np.testing.assert_array_equal(m.render_grid(state, layer, live),
                                              m.render_occ(state, layer, live, m.depth))
        t0 = perf_counter()
        for state in states:
            w._render_observation(*state)
        duration = perf_counter() - t0
        if idx:
            rows.append(dict(scene=p.stem, depth=m.depth, decisions=len(states),
                             physics_ticks=w._actual_tick, rollout_s=elapsed, observation_s=duration))
    n = sum(r['decisions'] for r in rows)
    t = sum(r['rollout_s'] for r in rows)
    report = dict(device='CPU', python=platform.python_version(), warmup_episodes=1,
                  num_decisions=n, observation_fps=n/sum(r['observation_s'] for r in rows),
                  decision_fps=n/t, simulated_seconds_per_second=sum(
                      r['physics_ticks'] for r in rows) / 20 / t, scenes=rows)
    print({k: v for k, v in report.items() if k != 'scenes'})
    args.out.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    run()
