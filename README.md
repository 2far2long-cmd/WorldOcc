<p align="center">
  <img src="docs/images/worldocc.png" width="116" alt="WorldOcc voxel globe with a car on a ring road">
</p>

<h1 align="center">WorldOcc</h1>

<p align="center">
  <strong>Real-Time Counterfactual Simulation in 3D Occupancy for Autonomous Driving</strong><br>
  Cong Feng<sup>1,2</sup>, Jiakai Wang<sup>2,*</sup>, Haozheng Wang<sup>3</sup>, Pu Feng<sup>2</sup>, Xuesong Bai<sup>3</sup>, Hui He<sup>1</sup>, Xianglong Liu<sup>2,3,4</sup><br>
  <sub><sup>1</sup>Harbin Institute of Technology &nbsp;·&nbsp; <sup>2</sup>Zhongguancun Laboratory &nbsp;·&nbsp; <sup>3</sup>Beihang University<br>
  <sup>4</sup>State Key Laboratory of Software Development Environment &nbsp;·&nbsp; <sup>*</sup>Corresponding author</sub>
</p>

<p align="center">
  <img src="docs/images/logo-hit.png" height="62" alt="Harbin Institute of Technology">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/images/logo-zgclab.png" height="62" alt="Zhongguancun Laboratory">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/images/logo-buaa.png" height="62" alt="Beihang University">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.36881v2"><img alt="arXiv 2611.36881v2" src="https://img.shields.io/badge/arXiv-2611.36881v2-B31B1B?style=flat-square"></a>
  <a href="https://2far2long-cmd.github.io/page/"><img alt="Project page" src="https://img.shields.io/badge/Project-Website-315B88?style=flat-square"></a>
  <a href="https://2far2long-cmd.github.io/WorldOcc-Drive/"><img alt="Play WorldOcc Drive" src="https://img.shields.io/badge/WorldOcc_Drive-Play-00796B?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/HF-Boy/WorldOcc"><img alt="Hugging Face · 825 validation scenes" src="https://img.shields.io/badge/Hugging_Face-825_scenes-D89B18?style=flat-square"></a>
  <a href="LICENSE"><img alt="WorldOcc code license · MIT" src="https://img.shields.io/badge/Code-MIT-546880?style=flat-square"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="https://2far2long-cmd.github.io/WorldOcc-Drive/demo/WorldOcc-Drive.mp4">Watch demo</a> ·
  <a href="docs/DATA.md">Build scenes</a> ·
  <a href="docs/EVALUATION.md">Simulator API &amp; timing</a>
</p>

**WorldOcc** is a real-time 3D semantic occupancy simulator built on a **policy-scene disentangled architecture**. By decoupling static world geometry, non-planar 6-DoF road terrain, and dynamic actor templates offline from driving logs, WorldOcc synthesizes counterfactual 3D occupancy observations under arbitrary ego and traffic motions via two analytic rigid-body operators (**Ego Warp-Recenter** and **Actor Erase-Print**) paired with online 6-camera visibility masking.

[![WorldOcc counterfactual overview on nuScenes scene 0221](docs/images/counterfactual-overview.png)](docs/images/counterfactual-overview.png)

## News

- **`[2026-12-31]`** The **[v2 paper is ready](https://arxiv.org/abs/2611.36881v2)** on arXiv! Expanded [HF-Boy/WorldOcc](https://huggingface.co/datasets/HF-Boy/WorldOcc) to **825 validation scenes across 6 datasets** (official `nuPlan-Occ` val 200 & `Bench2Drive-V0.0.4` 220, plus updated 20 Hz dynamic tracks on `KITTI-360`), and upgraded [WorldOcc Drive](https://2far2long-cmd.github.io/WorldOcc-Drive/) with smooth 20 Hz dynamic traffic across all 6 datasets, 6-DoF elevation, online 6-camera visibility masking, and local `.wmap` drag-and-drop.
- **`[2026-12-20]`** Released the open-source WorldOcc clip-map simulator, local multi-dataset scene builders, and initial Hugging Face scene archives.
- **`[2026-11-27]`** Released the initial WorldOcc preprint on [arXiv](https://arxiv.org/abs/2611.36881v1).

## Interactive Web Simulator: WorldOcc Drive

Drive directly in your browser—zero installation, zero backend GPU—at **[WorldOcc Drive](https://2far2long-cmd.github.io/WorldOcc-Drive/)** (WebGL2, 6 datasets, 6 palettes, live dynamic elevation, real-time 6-camera visibility mask, and `Static / Recorded / IDM` traffic).

[![WorldOcc Drive interactive WebGL2 simulator on PandaSet 021](docs/images/drive-interface.png)](docs/images/drive-interface.png)

## Quick start

Run a synthetic counterfactual crossing in under a minute (only NumPy required; see [docs/INSTALL.md](docs/INSTALL.md) for the full CPU/CUDA stack and [docs/EVALUATION.md](docs/EVALUATION.md) for the Python API and throughput benchmarks):

```bash
python -m pip install numpy
python -m examples.clip_smoke
```

The same vehicle crosses the road twice at 20 Hz with swept collision checks: coasting makes contact at 0.65 s, while braking clears the crossing through the end of the 3 s clip.

## Scene assets (825 scenes across 6 datasets)

Request access to **825 reconstructed 3D occupancy scenes** from [HF-Boy/WorldOcc](https://huggingface.co/datasets/HF-Boy/WorldOcc) (pinned revision [`fbf18319`](https://huggingface.co/datasets/HF-Boy/WorldOcc/tree/fbf183192b846328946a49b12f881bc26120a925)). One manually reviewed request covers all six collections. [Register with Waymo](https://waymo.com/open/) and accept the [Waymo terms](https://waymo.com/open/terms/) before requesting access, and review the [per-dataset terms](https://huggingface.co/datasets/HF-Boy/WorldOcc/blob/main/LICENSE.md) before use.

| Download | Coverage | Height layers | Terms |
| --- | --- | --- | --- |
| [nuScenes ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/nuScenes/WorldOcc-nuScenes.zip?download=true) | All 150 validation scenes, 6,019 keyframes | 16 | [Motional terms](https://www.nuscenes.org/terms-of-use), CC BY-NC-SA 4.0 and [Occ3D notice](https://github.com/Tsinghua-MARS-Lab/Occ3D#license) |
| [Waymo ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/Waymo/WorldOcc-Waymo-val.zip?download=true) | 202 Occ3D-Waymo validation segments, 8,069 keyframes | 16 | [Waymo terms](https://waymo.com/open/terms/) and [Occ3D notice](https://github.com/Tsinghua-MARS-Lab/Occ3D#license) |
| [nuPlan-Occ ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/nuPlan-Occ/WorldOcc-nuPlan-val200.zip?download=true) | 200 official validation split scenes (UniScene-V2), 8,000 keyframes | 12 | [nuPlan terms](https://www.nuscenes.org/terms-of-use) and CC BY-NC-SA 4.0 |
| [KITTI-360 ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/KITTI-360/WorldOcc-KITTI-360-val.zip?download=true) | 46 clips from SSCBench drive 0006, 1,812 keyframes | 12 | [CC BY-NC-SA 3.0](https://github.com/ai4ce/SSCBench/blob/main/dataset/KITTI-360/README.md#license) |
| [Bench2Drive ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/Bench2Drive/WorldOcc-Bench2Drive-val220.zip?download=true) | 220 stratified Bench2Drive-V0.0.4 scenes (44 scenarios × 5 routes), 7,683 keyframes | 12 | Apache-2.0 / Bench2Drive terms |
| [PandaSet ZIP](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/PandaSet/WorldOcc-PandaSet.zip?download=true) | 7 sequences from the [Duerr et al. validation list](https://arxiv.org/pdf/2103.02263#page=11), 560 source scans | 12 | CC BY 4.0 and PandaSet Dataset Terms of Use |

Each `.wmap` archive (~60 KB per 20 s clip) stores static occupancy, continuous 6-DoF road elevation, time-varying traffic, and a reference ego trajectory—no MapAPI or HD lane graph required.

> **Dataset & evaluation notes:** The primary paper benchmark evaluates **818 clips** (31,583 keyframes) across the five full benchmarks (`nuScenes` 150, `Waymo` 202, `nuPlan-Occ` 200, `KITTI-360` 46, and `Bench2Drive-V0.0.4` 220), while the Hugging Face release ships **825 clips** by adding the full 7-sequence `PandaSet` validation list (the paper separately reports a 3-clip `PandaSet` compatibility check on sequences `021`, `027`, and `095`). Occ3D-nuScenes (150) and Occ3D-Waymo (202) include 16-layer occupancy and continuous 6-DoF road elevation; `PandaSet` occupancy is reconstructed from semantic LiDAR and tracked cuboids; `KITTI-360` and `Bench2Drive` archives include 20 Hz dynamic actor tracks. The legacy `nuPlan-100` and `CarlaSC-27` archives from the historical 532-scene release are **not** part of the current 825-scene release (see [docs/DATA.md](docs/DATA.md#download-reconstructed-maps) for historical 532-scene and 405-scene revisions).

Download, verify, and run a scene from the pinned Hugging Face revision (see [docs/DATA.md](docs/DATA.md#download-reconstructed-maps) for all six [SHA-256 digests](https://huggingface.co/datasets/HF-Boy/WorldOcc/blob/fbf183192b846328946a49b12f881bc26120a925/SHA256SUMS) and historical 532-scene / 405-scene snapshots):

```bash
python -m pip install -U 'huggingface_hub>=1.0,<2'
hf auth login
REV=fbf183192b846328946a49b12f881bc26120a925
hf download HF-Boy/WorldOcc nuScenes/WorldOcc-nuScenes.zip SHA256SUMS --repo-type dataset --revision "$REV" --local-dir cache/worldocc
(cd cache/worldocc && grep nuScenes SHA256SUMS | shasum -a 256 -c -)
python -m zipfile -e cache/worldocc/nuScenes/WorldOcc-nuScenes.zip data/WorldOcc
python -m tools.clip_map.bundle verify data/WorldOcc/nuScenes/maps
python -m tools.bench_clip --clip-root data/WorldOcc/nuScenes/maps --n-scenes 1 --out worldocc-cpu-smoke.json
```

### Local scene builders

Build `.wmap` scenes locally from your own authorized raw datasets (full recipes in [docs/DATA.md](docs/DATA.md)):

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

## Acknowledgements

We thank the teams who made the [scene builders](docs/DATA.md) and simulator components possible: [Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D) (nuScenes and Waymo occupancy labels), [SSCBench](https://github.com/ai4ce/SSCBench) (KITTI-360 labels), [OpenScene](https://github.com/OpenDriveLab/OpenScene) and [UniScene](https://huggingface.co/datasets/Arlolo0/Nuplan-Occupancy) (nuPlan logs and occupancy), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive) (V0.0.4 interactive 3D occupancy scenarios), [PandaSet](https://pandaset.org/), [CarlaSC](https://umich-curly.github.io/CarlaSC.github.io/) (historical 532-scene release), and [HUGSIM](https://github.com/hyzhou404/HUGSIM) (vehicle controller reference).

## Citation and licensing

```bibtex
@misc{worldocc2026,
  title={WorldOcc: Real-Time Counterfactual Simulation in 3D Occupancy for Autonomous Driving},
  author={Cong Feng and Jiakai Wang and Haozheng Wang and Pu Feng and Xuesong Bai and Hui He and Xianglong Liu},
  year={2026},
  eprint={2611.36881},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2611.36881}
}
```

See [CITATION.cff](CITATION.cff) for citation metadata, [LICENSE](LICENSE) (MIT) for WorldOcc code, [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for adapted components, and [docs/RELEASE.md](docs/RELEASE.md) for release verification checks. Dataset terms remain separate; this repository contains no recorded scenes, sensor images, annotations, or model weights.
