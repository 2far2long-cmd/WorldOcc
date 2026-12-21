# Validation scope

| Check | Coverage |
| --- | --- |
| Crossing example | Offline synthetic scene, two ego actions, sub-decision contact |
| Scene builders | Sample conversions for all six [input families](DATA.md). Waymo and nuPlan checked with paired local archives. KITTI-360 checked with a prepared pose manifest. Synthetic tests also cover the Waymo and nuPlan metadata joins |
| nuScenes | Validation index from original tables and Occ3D, 6,019 samples and 150 rebuilt scenes matched the evaluation inventory byte for byte |
| Bench | Recorded and learned traffic exercised on real scenes. Full clip-v2.1 evaluation in progress |
| Original publication | Used a retired transition. Previous scores and throughput are historical only |

The research checkout and this inference distribution have different package layouts. Passing a sample integration check does not establish full-run score parity. The distribution contains neither source datasets nor browser deployment services.

## Private release review · 2026-12-21

We tested the GitHub source at `338acbd` in a fresh macOS CPU environment with Python 3.12.14, NumPy 1.26.4, SciPy 1.17.1, Numba 0.68.1 and Shapely 2.2.0. All 22 tests in the [CPU installation instructions](INSTALL.md) passed. The crossing example reproduced both outcomes. The one-scene GT-Following command ran on nuScenes scene 0003 and reported a collision. This checks execution only.

The four ZIP hashes matched the [pinned Hugging Face release](https://huggingface.co/datasets/HF-Boy/WorldOcc/tree/75f840d263dbdb0e22e8fe12d9c98f0cd9c1f0b9). All 405 scene files matched their archive inventories. See [data access](DATA.md#download-reconstructed-scenes) and [checkpoint availability](MODELS.md). The synthetic crossing example requires no weights.

### Before making the repository public

- Complete the [source attribution review](../THIRD_PARTY_NOTICES.md). All three recorded upstream license files match their stored hashes. Verify the source revisions and changes for the two OccWorld tokenizer files, the HUGSIM and nuPlan controller utilities, the planner ports and the modified OpenMMLab tree.
- Reproduce the [Linux GPU installation](INSTALL.md#learned-planners-and-actor-policies) in a clean environment. Exercise the learned adapters and external integrations using the release package and authorized checkpoints.
- Recheck the intended Bench version and run the checks on the exact candidate. Keep the repository private until publication is authorized.

Run `python tools/check_release.py` for the source inventory and `python tools/check_release.py --for-publication` for the [remaining release checks](../release/status.json).
