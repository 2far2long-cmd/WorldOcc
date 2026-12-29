# Simulator Python API & Timing Benchmarks

Use [the prebuilt reconstructed scenes](DATA.md#download-reconstructed-scenes) or [build them locally](DATA.md#1-occ3d-nuscenes). The commands below assume `maps/val` (for the downloaded nuScenes archive, use `data/WorldOcc/nuScenes/maps`). The simulator reads `.wmap` clip archives directly without raw annotation files or HD lane graphs.

## Python simulator interface

Run a counterfactual rollout with any external ego planner or traffic controller from the repository root:

```python
import numpy as np
from pathlib import Path
from worldocc.simulator.clip_env import WorldOccBenchEnv

path = next(iter(sorted(Path("maps/val").glob("scene-*.wmap"))))
env = WorldOccBenchEnv(iter([{"clip_map_path": path}]))
obs, _ = env.reset()
while not env.world.done:
    speed = abs(float(obs["actor_velocity"][1]))
    plan = np.column_stack((speed * 0.5 * np.arange(1, 7), np.zeros(6)))
    obs, _, done, truncated, event = env.step(plan)
print(env.world.term_reason)
```

Coordinates are ego-relative metres (`x` forward, `y` left). Each plan specifies six XY waypoints spaced 0.5 s apart. The 20 Hz kinematic bicycle + iLQR controller executes up to ten 50 ms substeps with swept oriented-box collision tests before the next decision step.

## Throughput benchmarks (CPU & CUDA)

```bash
python -m tools.bench_clip --clip-root maps/val --n-scenes 10 --out cpu.json
python -m tools.bench_clip_gpu --clip-root maps/val --n-scenes 10 --out cuda.json
```

- **CPU (`tools.bench_clip`)**: Warms up on the first scene, then times full closed-loop stepping (tracking, integration, swept contact checks, and observation sampling) as well as cached observation sampling (`~651 Hz` on a single Intel Xeon Gold 6336Y CPU core).
- **CUDA (`tools.bench_clip_gpu`)**: Verifies exact dense-label equivalence against the CPU reference renderer and benchmarks resident static-grid, residual, and live-layer sampling (`~975 Hz` on an NVIDIA A800 GPU).
