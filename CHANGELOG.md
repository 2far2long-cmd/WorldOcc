# Changes

## WorldOcc 2.0

- Added clip-level static background fusion, actor template extraction, and dynamic timeline reconstruction (`worldocc-bench` protocol).
- Added 20 Hz completion checks at 95% route progress or within 2 m of the endpoint (retaining full episode duration for routes starting within 2 m unless contact or loss of support occurs).
- Reset iLQR controller state at each episode boundary for deterministic per-episode evaluation.
- Run planner decisions at 2 Hz with 20 Hz vehicle kinematics and swept collision checks.
- Added local scene builders for nuScenes, Waymo, nuPlan, PandaSet, KITTI-360, and CarlaSC, plus validation tools and a synthetic crossing example.
