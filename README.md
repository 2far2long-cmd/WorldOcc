<p align="center">
  <img src="docs/images/worldocc.png" width="116" alt="WorldOcc voxel globe with a car on a ring road">
</p>

<h1 align="center">WorldOcc</h1>

<p align="center">
  <strong>Real-Time Counterfactual Simulation in 3D Occupancy for Autonomous Driving</strong><br>
  Cong Feng, Jiakai Wang, Haozheng Wang, Pu Feng, Xuesong Bai, Hui He, Xianglong Liu
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.36881"><img alt="arXiv 2611.36881" src="https://img.shields.io/badge/arXiv-2611.36881-B31B1B?style=flat-square"></a>
  <a href="https://2far2long-cmd.github.io/page/"><img alt="Project page" src="https://img.shields.io/badge/Project-Website-315B88?style=flat-square"></a>
  <a href="https://2far2long-cmd.github.io/WorldOcc-Drive/"><img alt="Play WorldOcc Drive" src="https://img.shields.io/badge/WorldOcc_Drive-Play-00796B?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/HF-Boy/WorldOcc"><img alt="Hugging Face · 532 gated scenes" src="https://img.shields.io/badge/Hugging_Face-532_scenes-D89B18?style=flat-square"></a>
  <a href="LICENSE"><img alt="WorldOcc code license · MIT" src="https://img.shields.io/badge/Code-MIT-546880?style=flat-square"></a>
</p>

<p align="center">
  <a href="#try-a-crossing-in-under-a-minute">Quick start</a> ·
  <a href="https://2far2long-cmd.github.io/WorldOcc-Drive/demo/WorldOcc-Drive.mp4">Watch demo</a> ·
  <a href="docs/DATA.md">Build scenes</a> ·
  <a href="docs/EVALUATION.md">Run Bench</a>
</p>

> **Paper status:** [arXiv:2611.36881v1](https://arxiv.org/abs/2611.36881) is live; **paper v2 is coming soon.**

What happens if the ego vehicle brakes earlier, or another driver changes course? WorldOcc lets you test both counterfactual decisions on the same recorded street in real time. The planner acts at 2 Hz, while the simulator updates vehicle motion and checks for collisions at 20 Hz.

[![WorldOcc counterfactual overview on nuScenes scene 0221](docs/images/counterfactual-overview.png)](docs/images/counterfactual-overview.png)

## Architecture

[![WorldOcc pipeline showing clip reconstruction, ego-centered occupancy, actor placement and policy control](docs/images/clip-scene-method.png)](docs/images/clip-scene-method.png)

**How it works.** WorldOcc reconstructs static geometry, non-planar 6-DoF road elevation, actor templates, and tracks from a driving clip **(a)** and factorizes transitions into **Ego Warp-Recenter** **(b)** and **Actor Erase-Print** **(c)**. For controlled actors, the executed pose updates both the occupancy template and the oriented collision box, with built-in replay and kinematic heuristic traffic dynamics plus a modular `step(u_ego, u_actors)` API for external ego planners and traffic policies.

## Interactive Demo: WorldOcc Drive

Play directly in your browser at **[WorldOcc Drive](https://2far2long-cmd.github.io/WorldOcc-Drive/)** (WebGL 2, with Free Drive, Challenge, Replay, and Dual Mode).

[![WorldOcc Drive interactive simulator in Light mode](docs/images/drive-interface.png)](docs/images/drive-interface.png)

## Release timeline

| Date | Where | What changed |
| --- | --- | --- |
| Upcoming | [arXiv](https://arxiv.org/abs/2611.36881) | **Paper v2 coming soon** (updated manuscript aligned with the current codebase and experiments). |
| 2026-12-29 | [Hugging Face](https://huggingface.co/datasets/HF-Boy/WorldOcc/commit/7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091) | Expanded to **532 scenes across 6 datasets** (added 100 nuPlan and 27 CarlaSC Test clips; updated nuScenes & Waymo archives with 6-DoF elevation and refreshed `SHA256SUMS`). |
| 2026-12-28 | [Web demo](https://2far2long-cmd.github.io/WorldOcc-Drive/) | Upgraded WorldOcc Drive to `Static / Recorded / IDM` traffic modes plus real-time **Dynamic elevation** and **Visibility mask** toggles. |
| 2026-12-27 | [GitHub](https://github.com/2far2long-cmd/WorldOcc) | Streamlined repository to the core 3D occupancy simulator with non-planar 6-DoF elevation lifting and online 6-camera visibility masking; moved learned policies and sensor-rendering pipelines to dedicated downstream repositories. |
| 2026-12-20 | [Hugging Face](https://huggingface.co/datasets/HF-Boy/WorldOcc/tree/75f840d263dbdb0e22e8fe12d9c98f0cd9c1f0b9) | Initial gated release of 405 validation clips across nuScenes, Waymo, KITTI-360 and PandaSet (historical revision preserved in `docs/DATA.md`). |
| 2026-12-20 | [GitHub](https://github.com/2far2long-cmd/WorldOcc/commit/081544dfa6090ae18446e5c96de7f45a0ae38e76) | Released the WorldOcc clip-map simulator, local scene builders, and a runnable crossing example. |
| 2026-12-18 | [Browser demo](https://2far2long-cmd.github.io/WorldOcc-Drive/) | Launched WorldOcc Drive with synthetic crossings, recorded multi-dataset clips, and client-side WebGL2 simulation. |
| 2026-12-18 | [Project page](https://2far2long-cmd.github.io/page/) | Added the English overview video and side-by-side driving comparisons. |
| 2026-11-27 | [arXiv](https://arxiv.org/abs/2611.36881v1) | Submitted the original WorldOcc paper. |
| 2026-08-25 | [Project page](https://2far2long-cmd.github.io/page/) | Added the first version of the WorldOcc project website to GitHub. |

## Try a crossing in under a minute

From the repository root, run the following in a Python environment.

```bash
python -m pip install numpy
python -m examples.clip_smoke
```

The same vehicle crosses the road twice. Coasting produces contact at 0.65 s, between two decisions. Braking avoids contact through the end of the three-second clip. The example uses a synthetic scene and needs no downloads beyond NumPy.

## Scene assets

Request access to **532 reconstructed 3D occupancy scenes across 6 datasets** from [HF-Boy/WorldOcc](https://huggingface.co/datasets/HF-Boy/WorldOcc) (pinned revision [`7e1bf990`](https://huggingface.co/datasets/HF-Boy/WorldOcc/tree/7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091)). One manually reviewed request covers all six collections. [Register with Waymo](https://waymo.com/open/) and accept the [Waymo terms](https://waymo.com/open/terms/) before requesting access, even for a single collection. Each ZIP includes the scene files, inventory, attribution and license notices. Read the [per-dataset terms](https://huggingface.co/datasets/HF-Boy/WorldOcc/blob/main/LICENSE.md) before use. The software license does not cover the scenes.

| Download | Coverage | Height layers | Terms |
| --- | --- | --- | --- |
| [nuScenes ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091/nuScenes/WorldOcc-nuScenes.zip?download=true) | All 150 validation scenes, 6,019 keyframes *(Bench subset)* | 16 | [Motional terms](https://www.nuscenes.org/terms-of-use), CC BY-NC-SA 4.0 and [Occ3D notice](https://github.com/Tsinghua-MARS-Lab/Occ3D#license) |
| [Waymo ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091/Waymo/WorldOcc-Waymo-val.zip?download=true) | 202 Occ3D-Waymo validation segments, 8,069 keyframes | 16 | [Waymo terms](https://waymo.com/open/terms/) and [Occ3D notice](https://github.com/Tsinghua-MARS-Lab/Occ3D#license) |
| [nuPlan ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091/nuPlan/WorldOcc-nuPlan-100.zip?download=true) | 100 curated OpenScene scenarios, 3,740 keyframes | 12 | [nuPlan terms](https://www.nuscenes.org/terms-of-use) and CC BY-NC-SA 4.0 |
| [KITTI-360 ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091/KITTI-360/WorldOcc-KITTI-360-val.zip?download=true) | 46 clips from SSCBench drive 0006, 1,812 keyframes | 12 | [CC BY-NC-SA 3.0](https://github.com/ai4ce/SSCBench/blob/main/dataset/KITTI-360/README.md#license) |
| [CarlaSC ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091/CarlaSC/WorldOcc-CarlaSC-test.zip?download=true) | Full Cartesian/Test split (27 clips), 1,080 keyframes | 12 | CarlaSC / MotionSC research terms |
| [PandaSet ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091/PandaSet/WorldOcc-PandaSet.zip?download=true) | 7 sequences from the [Duerr et al. validation list](https://arxiv.org/pdf/2103.02263#page=11), 560 source scans | 12 | CC BY 4.0 and PandaSet Dataset Terms of Use |

Each `.wmap` represents one recorded clip (~60 KB per 20 s clip). It combines a static occupancy grid, continuous 6-DoF road elevation, time-varying traffic, and a reference ego trajectory. The simulator reads these files directly without MapAPI or a separate HD lane graph.

> **Bench subset note:** Only the **150 16-layer Occ3D-nuScenes validation scenes** are used for the WorldOcc Bench and cross-modal evaluation protocols. WorldOcc reconstructs PandaSet occupancy from semantic LiDAR and tracked cuboids; KITTI-360 and CarlaSC retain moving voxels without per-actor IDs. For nuScenes and nuPlan, [register with the data provider](https://www.nuscenes.org/nuscenes) and accept the linked terms before use.

After the [CPU installation](docs/INSTALL.md), download and verify the pinned nuScenes ZIP (matching the `SHA256SUMS` revision in [docs/DATA.md](docs/DATA.md#download-reconstructed-scenes)). The example verifies the validation scenes and runs one scene without any checkpoints.

```bash
python -m pip install -U 'huggingface_hub>=1.0,<2'
hf auth login
REV=7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091
hf download HF-Boy/WorldOcc nuScenes/WorldOcc-nuScenes.zip SHA256SUMS --repo-type dataset --revision "$REV" --local-dir cache/worldocc
(cd cache/worldocc && grep nuScenes SHA256SUMS | shasum -a 256 -c -)
python -m zipfile -e cache/worldocc/nuScenes/WorldOcc-nuScenes.zip data/WorldOcc
python -m tools.clip_map.bundle verify data/WorldOcc/nuScenes/maps
python -m tools.bench_clip data/WorldOcc/nuScenes/maps/scene-0092.wmap
```

See [download commands, pinned SHA-256 checksums, and historical 405-scene revision notes](docs/DATA.md#download-reconstructed-scenes) for all six collections.

### Local scene builders

Build Waymo, nuPlan and CarlaSC scenes locally. Use your own authorized inputs. Run the examples from the checkout root and replace the source paths. The linked recipes describe the expected layouts and input metadata.

| Dataset | Input preparation | Builder |
| --- | --- | --- |
| [Occ3D-Waymo](docs/DATA.md#2-occ3d-waymo) | Processed validation labels and matching KITTI-style box metadata | [Waymo adapter](tools/clip_map/waymo.py) |
| [nuPlan](docs/DATA.md#3-nuplan-occupancy-and-openscene) | Dense 0.5 m occupancy and an aligned OpenScene log | [nuPlan adapter](tools/clip_map/nuplan.py) |
| [CarlaSC](docs/DATA.md#6-carlasc) | Cartesian Test labels and poses | [CarlaSC builder](tools/clip_map/carlasc.py) |

```bash
python -m tools.clip_map.assets waymo --scene 7 --source /path/to/occ3d-waymo \
  --metadata /path/to/waymo_infos_val.pkl --out maps/waymo
python -m tools.clip_map.assets nuplan --scene 77 --source /path/to/dense-occ \
  --metadata /path/to/log.pkl --start 0 --length 40 --out maps/nuplan
python -m tools.clip_map.carlasc carlasc-light --source /path/to/Cartesian/Test --out maps/carla
python -m tools.clip_map.assets inspect maps/waymo/*.wmap maps/nuplan/*.wmap maps/carla/*.wmap
```

## Build and evaluate a scene

1. [Install the CPU stack](docs/INSTALL.md). CUDA is optional for basic rollouts.
2. [Download the validation scenes](docs/DATA.md#download-reconstructed-scenes) or [build them locally](docs/DATA.md#1-occ3d-nuscenes).
3. [Run simulator benchmarks](docs/EVALUATION.md) or plug external ego/actor policies into `step(u_ego, u_actors)` via [WorldOccBenchEnv](worldocc/simulator/clip_env.py).

## Notes

WorldOcc reconstructs static geometry and actor templates offline from full driving clips to support counterfactual ego and actor interventions in 3D semantic occupancy. See [release verification](docs/RELEASE.md) for environment checks and data inventory verification.

## Acknowledgements

We thank the **I²-World**, [OccWorld](https://github.com/wzzheng/OccWorld) and [MMDetection3D](https://github.com/open-mmlab/mmdetection3d) teams for the code we built on for occupancy tokenization and 3D perception. [HUGSIM](https://github.com/hyzhou404/HUGSIM) informed our vehicle controller and closed-loop scoring. We also thank the **WorldEngine**, **DOME** and **DynamicCity** teams for sharing their research on driving scene generation.

We thank the teams who made the [scene builders](docs/DATA.md) possible. [Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D) provided occupancy labels for nuScenes and Waymo, and [SSCBench](https://github.com/ai4ce/SSCBench) provided them for KITTI-360. We reconstructed PandaSet occupancy from its semantic LiDAR labels and 3D cuboids. Our other builders use nuPlan logs with [OpenScene](https://github.com/OpenDriveLab/OpenScene) and [UniScene’s occupancy labels](https://huggingface.co/datasets/Arlolo0/Nuplan-Occupancy), and [CarlaSC](https://umich-curly.github.io/CarlaSC.github.io/) occupancy grids.

## Citation and licensing

See [CITATION.cff](CITATION.cff) for the paper and authors. The [MIT license](LICENSE) covers WorldOcc contributions. [Third-party notices](THIRD_PARTY_NOTICES.md) describe adapted code. Dataset terms and model terms remain separate. The Git repository contains no recorded scenes, sensor images, annotations or weights.
