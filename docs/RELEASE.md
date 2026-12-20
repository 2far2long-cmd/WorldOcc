# Validation scope

| Check | Coverage |
| --- | --- |
| Crossing example | Offline synthetic scene, two ego actions, sub-decision contact |
| Scene builders | Sample conversions for all six [input families](DATA.md). Waymo and nuPlan checked with paired local archives. KITTI-360 checked with a prepared pose manifest. Synthetic tests also cover the Waymo and nuPlan metadata joins |
| nuScenes | Validation index from original tables and Occ3D, 6,019 samples and 150 rebuilt scenes matched the evaluation inventory byte for byte |
| Bench | Recorded and learned traffic exercised on real scenes. Full clip-v2.1 evaluation in progress |
| Original publication | Used a retired transition. Previous scores and throughput are historical only |

The research checkout and this inference distribution have different package layouts. Passing a sample integration check does not establish full-run score parity. The distribution contains neither source datasets nor browser deployment services.

The [status file](../release/status.json) tracks remaining work on third-party attribution, a clean GPU installation, model and data availability, external integrations and authorization to publish. Use `python tools/check_release.py` for the source inventory. The separate `--for-publication` check also evaluates these unresolved items.
