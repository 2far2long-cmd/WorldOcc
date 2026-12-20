# Library entry points

- [ClipMap](simulator/clip_map.py) loads a reconstructed occupancy map and actor timeline.
- [ClipDrive](simulator/clip_drive.py) applies keyboard actions and scripted interventions.
- [WorldOccBenchEnv](simulator/clip_env.py) executes plans through the [clip world](simulator/clip_world.py).
- [Learned traffic](eval/closedloop/learned_traffic.py) drives selected actors with frozen policies.
- [Episode scoring](metrics/clip_metrics.py) consumes the simulator's recorded events.

See the [asset preparation guide](../docs/DATA.md) and [evaluation protocol](../docs/EVALUATION.md).
