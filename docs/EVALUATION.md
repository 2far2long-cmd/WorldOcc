# WorldOcc-Bench on reconstructed occupancy scenes

Use [the 150 prebuilt nuScenes validation scenes](DATA.md#download-reconstructed-scenes) or [build them locally](DATA.md#1-occ3d-nuscenes). Commands below assume `maps/val`. For the prebuilt collection, replace that path with `data/WorldOcc/nuScenes/maps`. The entry point discovers `scene-*.wmap` in lexicographic order. Keep a single split and depth in that directory. No raw annotation file is read during a rollout.

Use a dedicated output directory for **WorldOcc-Bench** evaluations. Reconstructed scenes and checkpoints are shared across settings.

## Recorded traffic

```bash
python scripts/eval_closedloop.py --clip-root maps/val --planner gt \
  --n-scenes 150 --out-json results/gt.json
python scripts/eval_closedloop.py --clip-root maps/val --planner go-straight \
  --n-scenes 150 --out-json results/go-straight.json
```

For an independent planner, use the following interface from the project root.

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

Coordinates are ego-relative metres, x forward and y left. Each plan contains six absolute XY waypoints spaced 0.5 s apart. The iLQR controller executes at most ten 50 ms substeps, with swept collision checks, before the next plan. The planner receives dense occupancy, motion history and a coarse command derived from the recorded route. GT-Following has privileged route access. The evaluation wrapper returns a zero reward placeholder. The metric implementation scores the trajectory separately.

## Learned traffic and the full matrix

Install the [model dependencies](INSTALL.md) and required [checkpoints](MODELS.md) first. Normal uses the BC actor. Adversarial uses the PPO actor. Both use a frozen tokenizer and Drive's bounded waypoint controller. The actor observes ego-relative state and the driven scene. The optional scripted driving demo policies do not fill these benchmark cells.

```bash
python scripts/eval_closedloop.py --clip-root maps/val --planner gt \
  --traffic normal --schedule temporal --k 4 --seed 1 --n-scenes 3
python scripts/bench_3level.py --clip-root maps/val --out-root results --dry-run
python scripts/bench_3level.py --clip-root maps/val --out-root results
python scripts/bench_3level.py --clip-root maps/val --out-root results --summary-only
```

The default driver runs 12 planners, one Recorded cell and 40 cells per learned mode per planner. Spatial selects up to 1, 2 or 4 actors at one start. Temporal makes up to 1, 2, 4, 8 or 16 attempts at distinct starts. Both use seeds 1–5. Selection is seeded by scene ID and seed, using the reference route and class-dependent reach for matched candidates. An early stop, missing track or insufficient candidates can reduce realized counts. Selected tracks stay controlled until termination. Unselected actors advance on the scene clock. The 972 cells cover 145,800 episodes. Use a separate output root for each protocol, checkpoint set and split. Interrupted runs can resume completed cells. The driver checks planner, mode, seed, schedule, scene count and scene digests. Keep code and weights fixed across resumes.

To split a cell, use disjoint `--skip` and `--n-scenes` ranges and a distinct `--out-json` for each. Combine only matching shards with `python scripts/eval_closedloop.py --combine results/gt/s*.json --out-json results/gt.json`.

## Scores and limits

At 20 Hz, test each proposed ego footprint against scene support before committing the pose. A contact on that tick takes precedence over a finish. Otherwise the first accepted ego centre within 2 m of the last reference point **or** at least 95% along the reference polyline ends the episode with `term=finish` and `rc=1`. Progress uses the arc length to the nearest point on the continuous polyline divided by its total length. A finish on the last tick takes precedence over timeout.

If the first and last reference positions are at most 2 m apart, disable both finish tests for the entire episode. Contact and loss of support still stop the rollout. Reaching the time limit yields `scene_end`. For any stop other than `finish`, use the final projected progress as RC, including the existing value 1 for a zero-length route. Count successes with `term` or `finish_episodes`. The per-scene fields `projected_rc`, `start_distance_m` and `end_distance_m` retain the underlying geometry.

There is no distance-to-reference cutoff. Per-step PDMS is NC × DAC × (5 × TTC + 2 × comfort) / 7. The WorldOcc-Score in the summary is 100 times the mean of each episode's mean PDMS multiplied by its own route completion. Individual diagnostic components and the per-scene driving_score stay in [0, 1]. Each complete schedule/count/seed cell has equal weight within its mode. Average the three mode scores with equal weights for the overall score.

DAC uses observed ground. TTC uses future boxes at 0.5 s and 1 s. Recorded traffic can query the recorded traffic timeline after an early stop. Controlled traffic uses the realized box history up to termination. Unavailable horizons add no conflict and are counted in `ttc_missing_horizons`. Report missing coverage when comparing settings. The protocol differs from the original publication.

## Timing

```bash
python -m tools.bench_clip --clip-root maps/val --n-scenes 10 --out cpu.json
python -m tools.bench_clip_gpu --clip-root maps/val --n-scenes 10 --out cuda.json
```

The CPU script warms up on the first scene, then times GT-Following from the first plan to the last observation, excluding reset, offline scene reconstruction and scoring. It separately times observation rendering on the driven poses with cached traffic frames. The CUDA microbenchmark compares dense labels with the reference renderer and times resident static-grid, residual and live-layer sampling at 30 poses. It excludes actor preparation, transfers, control, collision checking and scoring. It is a standalone operator benchmark. The rollout path uses the CPU sampler. Decisions per wall second, physics ticks and rendered browser frames have different meanings.
