# Build scene assets locally

All commands run from the repository root. Obtain source files from their providers under the terms for your use. The local builders make no network requests. Only load trusted pickle files and checkpoints. The default output contains occupancy and motion, with no RGB images. Use a separate directory for each dataset, split and depth.

| Input | Builder | Motion | Output |
| --- | --- | --- | --- |
| Occ3D-nuScenes + nuScenes | `nuscenes`, `build_bench` | annotated instance IDs | 16 layers (12 optional) |
| Occ3D-Waymo + matching box metadata | `assets waymo` | associated 10 Hz boxes | 12 or 16 layers |
| nuPlan-Occupancy + OpenScene | `assets nuplan` | annotated track tokens | 12 layers |
| SSCBench-KITTI-360 + KITTI-360 | `kitti_poses`, `kitti360` | untracked dynamic voxels | 12 layers |
| PandaSet semantic LiDAR and cuboids | `pandaset` | tracked cuboids | 12 layers |
| CarlaSC Cartesian Test | `carlasc` | untracked dynamic voxels | 12 layers |

<a id="download-reconstructed-maps"></a>

## Download reconstructed scenes

Each `.wmap` file stores a reconstructed 3D occupancy scene. We retain the `maps/` directory and the `maps` field in `inventory.json` for compatibility with existing loaders.

All six archives (**825 reconstructed scenes** across nuScenes, Waymo, nuPlan-Occ, KITTI-360, Bench2Drive-V0.0.4, and PandaSet) share [one gated dataset](https://huggingface.co/datasets/HF-Boy/WorldOcc). The primary paper benchmark evaluates **818 clips** (31,583 keyframes) across the five full benchmarks (`nuScenes` 150, `Waymo` 202, `nuPlan-Occ` 200, `KITTI-360` 46, and `Bench2Drive-V0.0.4` 220), while the Hugging Face release ships **825 clips** by including all 7 `PandaSet` validation sequences (the paper separately reports a 3-clip `PandaSet` compatibility check on sequences `021`, `027`, and `095`). Legacy `nuPlan-100` (`nuPlan/WorldOcc-nuPlan-100.zip`) and `CarlaSC-27` (`CarlaSC/WorldOcc-CarlaSC-test.zip`) are **not** part of the current 825-scene release; they remain accessible only under the historical 532-scene revision below.

[Register with Waymo](https://waymo.com/open/), accept its [terms](https://waymo.com/open/terms/) and request access on Hugging Face. This applies even if you only need nuScenes. Review the [per-collection terms](https://huggingface.co/datasets/HF-Boy/WorldOcc/blob/main/LICENSE.md). For nuScenes and nuPlan, [register](https://www.nuscenes.org/nuscenes) and accept the [Motional terms](https://www.nuscenes.org/terms-of-use).

Once approved, sign in with the approved account. Always pass the same pinned `--revision` for both archive downloads and `SHA256SUMS` verification, and extract into a fresh directory to avoid mixing revisions.

```bash
python -m pip install -U 'huggingface_hub>=1.0,<2'
hf auth login
REV=fbf183192b846328946a49b12f881bc26120a925
hf download HF-Boy/WorldOcc --repo-type dataset --revision "$REV" --include '*/*.zip' SHA256SUMS --local-dir cache/worldocc
(cd cache/worldocc && shasum -a 256 -c SHA256SUMS)
```

Expected SHA-256 digests for the current pinned revision [`fbf183192b846328946a49b12f881bc26120a925`](https://huggingface.co/datasets/HF-Boy/WorldOcc/blob/fbf183192b846328946a49b12f881bc26120a925/SHA256SUMS) (**825 scenes, 6 datasets**):

| Archive | Scenes | SHA-256 (`fbf18319`) |
| --- | ---: | --- |
| [`nuScenes/WorldOcc-nuScenes.zip`](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/nuScenes/WorldOcc-nuScenes.zip?download=true) *(Bench subset)* | 150 | `c03c6edaeb362cce973f457f117038c4cc03cd2dd9c12a943f0302a25e191e6a` |
| [`Waymo/WorldOcc-Waymo-val.zip`](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/Waymo/WorldOcc-Waymo-val.zip?download=true) | 202 | `d2d5791a23bdeec72d929a51d59da008531e6feeec180bcf69837a8eba69dda4` |
| [`nuPlan-Occ/WorldOcc-nuPlan-val200.zip`](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/nuPlan-Occ/WorldOcc-nuPlan-val200.zip?download=true) *(official val split)* | 200 | `bd2537848dc676ae1f525e1dd9aaa1defa72d2bad543c8cbe96f58fc387fef5a` |
| [`KITTI-360/WorldOcc-KITTI-360-val.zip`](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/KITTI-360/WorldOcc-KITTI-360-val.zip?download=true) *(updated 20 Hz tracks)* | 46 | `ed96981e132a76d437245cb137279e2c3b20917ed941bdf901e92f69302b9042` |
| [`Bench2Drive/WorldOcc-Bench2Drive-val220.zip`](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/Bench2Drive/WorldOcc-Bench2Drive-val220.zip?download=true) *(V0.0.4, 44 × 5)* | 220 | `23efed80cb4db73753cba9cb4d39bb69ed6b6f35fdb5af138bcb16ebf0d55c73` |
| [`PandaSet/WorldOcc-PandaSet.zip`](https://huggingface.co/datasets/HF-Boy/WorldOcc/resolve/fbf183192b846328946a49b12f881bc26120a925/PandaSet/WorldOcc-PandaSet.zip?download=true) *(7 val; 3-clip paper check)* | 7 | `6e7dce9dd82de483b7671110480cf65f42385362b446e7813307e38a230f72af` |

For a single collection, replace `'*/*.zip'` with its archive path above and verify against the matching line of [SHA256SUMS](https://huggingface.co/datasets/HF-Boy/WorldOcc/blob/fbf183192b846328946a49b12f881bc26120a925/SHA256SUMS) before extracting. Run only the extraction commands for the collections you downloaded:

```bash
python -m zipfile -e cache/worldocc/nuScenes/WorldOcc-nuScenes.zip data/WorldOcc
python -m tools.clip_map.bundle verify data/WorldOcc/nuScenes/maps

python -m zipfile -e cache/worldocc/Waymo/WorldOcc-Waymo-val.zip data/WorldOcc
python -m tools.clip_map.bundle verify data/WorldOcc/Waymo/maps

python -m zipfile -e cache/worldocc/nuPlan-Occ/WorldOcc-nuPlan-val200.zip data/WorldOcc
python -m tools.clip_map.assets inspect data/WorldOcc/nuPlan-Occ/*.wmap > /dev/null

python -m zipfile -e cache/worldocc/KITTI-360/WorldOcc-KITTI-360-val.zip data/WorldOcc
python -m tools.clip_map.assets inspect data/WorldOcc/KITTI-360/validation/maps/*.wmap > /dev/null

python -m zipfile -e cache/worldocc/Bench2Drive/WorldOcc-Bench2Drive-val220.zip data/WorldOcc/Bench2Drive
python -m tools.clip_map.assets inspect data/WorldOcc/Bench2Drive/*.wmap > /dev/null

python -m zipfile -e cache/worldocc/PandaSet/WorldOcc-PandaSet.zip data/WorldOcc
python -m tools.clip_map.bundle verify data/WorldOcc/PandaSet/maps
```

> **Historical 532-scene revision (`7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091`):** The earlier 6-dataset snapshot contained 532 scenes (`nuScenes` 150, `Waymo` 202, legacy `nuPlan-100` 100, `KITTI-360` 46, legacy `CarlaSC-27` 27, `PandaSet` 7). Neither `nuPlan-100` nor `CarlaSC-27` is included in the current 825-scene release. To reproduce or verify that historical snapshot, pin `REV=7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091` and check against [its revision-specific `SHA256SUMS`](https://huggingface.co/datasets/HF-Boy/WorldOcc/blob/7e1bf9900ef24e9917fb4f889efd2b9e5cbb1091/SHA256SUMS).

> **Historical 405-scene revision (`75f840d263dbdb0e22e8fe12d9c98f0cd9c1f0b9`):** The initial 2026-12-20 release contained 405 scenes across 4 collections (`nuScenes` 150, `Waymo` 202, `KITTI-360` 46, `PandaSet` 7) prior to updating `nuScenes`/`Waymo` with 6-DoF elevation and adding `nuPlan` and `CarlaSC` (later superseded by `nuPlan-Occ` 200 and `Bench2Drive-V0.0.4` 220). To reproduce or verify that historical snapshot, pin `REV=75f840d263dbdb0e22e8fe12d9c98f0cd9c1f0b9` and check against [its revision-specific `SHA256SUMS`](https://huggingface.co/datasets/HF-Boy/WorldOcc/blob/75f840d263dbdb0e22e8fe12d9c98f0cd9c1f0b9/SHA256SUMS).

If a mirror is missing the pinned revision, use the official Hugging Face endpoint. Point the simulator at the extracted `maps/` directory, for example `data/WorldOcc/nuScenes/maps`. Verification opens every scene and can take several minutes for nuScenes. On a mismatch, download the pinned version again into a fresh directory. Keep the included notices with the scenes.

## 1. Occ3D-nuScenes

Install the nuScenes devkit in the asset environment. Set `NUS` to the directory containing the official `v1.0-trainval/` tables and `GTS` to the Occ3D directory containing `scene-XXXX/<sample_token>/labels.npz`. The builder reads `semantics` in XYZ order, 200 × 200 × 16, with labels 0–17. It matches the exact sample token, uses the LIDAR_TOP timestamps and extrinsics, and obtains persistent object IDs from the annotations.

```bash
python -m pip install nuscenes-devkit
export NUS=/path/to/nuscenes GTS=/path/to/occ3d/gts
python -m tools.clip_map.nuscenes --root "$NUS" --gts "$GTS" \
  --split val --max-scenes 1 --out cache/pilot.pkl
python -m tools.clip_map.build_bench --infos cache/pilot.pkl \
  --archive-dir cache/pilot --out maps/pilot --depth 16 --workers 1
python -m tools.clip_map.assets inspect maps/pilot/*.wmap
python scripts/eval_closedloop.py --clip-root maps/pilot --planner gt --n-scenes 1
```

For the complete validation split, remove the pilot limit and use fresh output paths.

```bash
python -m tools.clip_map.nuscenes --root "$NUS" --gts "$GTS" --split val --out cache/val.pkl
python -m tools.clip_map.build_bench --infos cache/val.pkl \
  --archive-dir cache/val --out maps/val --depth 16 --workers 4
python -m tools.clip_map.assets inspect maps/val/*.wmap > cache/val-inventory.json
```

Expect 150 scenes. For a mini installation use `--split mini_val` and matching labels. Index creation refuses to overwrite an existing pickle. The builder reuses nonempty scene archives by name. Use `--rebuild-archives` after changing the source or choose a new cache. A compatible existing `world-nuscenes_infos_val.pkl` can replace the index. Each row of its `infos` list must contain scene_token, timestamp, occ_path (sample directory), ego2global_rotation (wxyz), ego2global_translation, ego_from_sensor, gt_boxes (sensor XYZ, length, width, height, yaw), gt_names and aligned instance_tokens. Verify the box convention before using another converter.

## 2. Occ3D-Waymo

Register with [Waymo](https://waymo.com/open/), accept the [Waymo Dataset License](https://waymo.com/open/terms/) and read the [Occ3D terms](https://github.com/Tsinghua-MARS-Lab/Occ3D#license). Keep generated scenes local. Start with the processed validation split and its synchronized KITTI-style Waymo info pickle. The adapter expects `validation/007/000_04.npz`, `001_04.npz` and so on, with `voxel_label` and a 4 × 4 `ego2global` matrix. The info list must have `image.image_idx % 1000000 = 1000 × scene + frame`, `annos` (name, location, dimensions in length/height/width order, rotation_y), and `calib` (Tr_velo_to_cam and R0_rect, both 4 × 4). The raw Waymo TFRecords alone do not satisfy this interface.

```bash
python -m tools.clip_map.assets waymo --scene 7 --source /path/to/occ3d-waymo \
  --metadata /path/to/waymo_infos_val.pkl --out maps/waymo
```

The conversion associates same-class boxes across adjacent observations with a 3.5 m distance gate. IDs are estimates. It preserves native 10 Hz tracks, samples occupancy every fifth frame and trims to a common endpoint. To use an existing paired archive instead, run `python -m tools.clip_map.assets archive --archive /path/to/waymo-007.npz --out maps/waymo`. The archive contains scene, hz, ref, rt and annotations. See [the writer](../tools/clip_map/waymo.py) for exact fields.

## 3. nuPlan-Occupancy and OpenScene

Check the [nuPlan terms](https://www.nuscenes.org/terms-of-use), [OpenScene data license](https://github.com/OpenDriveLab/OpenScene#license-and-citation) and permissions for the [occupancy labels](https://huggingface.co/datasets/Arlolo0/Nuplan-Occupancy) separately. Use processed dense 0.5 m occupancy, one `<sample_token>.npz` under the source tree per sample. The `occ` array must be 200 × 200 × 16 with origin (−50, −50, −3) m. The input is distinct from the 0.125 m sparse format. Supply a matching OpenScene log pickle containing time-ordered records with token, timestamp in microseconds, sample_prev, sample_next, ego2global, identity lidar2ego, and anns containing track_tokens, gt_boxes and gt_names. Boxes are ego-aligned XYZ, length, width, height, yaw. Choose a contiguous 2 Hz range and a local numeric scene ID.

```bash
python -m tools.clip_map.assets nuplan --scene 77 --source /path/to/dense-occ \
  --metadata /path/to/log.pkl --start 0 --length 40 --out maps/nuplan
```

The join rejects duplicate tokens, broken sample chains and unsupported poses. The occupancy grid is resampled at 0.4 m. For a pre-joined file, use `--archive /path/to/77.npz` in place of `--source` and `--metadata`. [The adapter](../tools/clip_map/nuplan.py) specifies the 2 Hz time checks, class remapping and local track format.

## 4. SSCBench-KITTI-360

Place `perspective.txt` and `calib_cam_to_velo.txt` in `data/kitti/calibration/`. Place the 256 × 256 × 32 uint16 voxel labels in `data/kitti/kitti-0000/voxels/`. Pair the local SSCBench frame numbers with global KITTI-360 numbers using the sequence mapping. The example starts at local 8160 and global 8703. Change both values for another segment. The pose file has a frame index followed by the 16 entries of a rectified camera-to-world matrix.

```bash
python -m tools.clip_map.kitti_poses --poses /path/to/cam0_to_world.txt \
  --root data/kitti/kitti-0000 --first-local 8160 --first-global 8703
python -m tools.clip_map.kitti360 kitti-0000 --source data/kitti --out maps/kitti
```

The first command writes `poses.json` for 40 aligned samples with a stride of five. Skip it if you already have this manifest. Check the alignment at both endpoints. Choose a different continuous range if a pose is missing.

## 5. PandaSet

Install pandas. Under `data/panda/021/` keep `lidar/poses.json`, `annotations/semseg/classes.json` and matched `00.pkl.gz` through `79.pkl.gz` under each of `lidar/`, `annotations/semseg/` and `annotations/cuboids/`. Point rows and semantic rows must correspond. The adapter fits a local road plane, fuses nearby static scans, and reconstructs moving objects from the current scan and cuboids.

```bash
python -m pip install pandas
python -m tools.clip_map.pandaset pandaset-021 --source data/panda --out maps/panda
```

A full eight-second log yields 16 keyframes, 7.5 seconds between endpoints. KITTI-360 and PandaSet accept an optional `--front` to build a local preview with Pillow and matching camera files. Keep previews separate from any shared inventory.

## 6. CarlaSC

Obtain the [CarlaSC Cartesian Test split](https://umich-curly.github.io/CarlaSC.github.io/download/) from its provider. Provide the Cartesian Test directory containing `Town10_Light/cartesian/poses.txt` (one flattened 3 × 4 transform per frame) and `evaluation/001580.label` etc. under the same cartesian folder. Labels are uint32 arrays of size 128 × 128 × 8. The presets sample 40 frames at stride five starting at Light 1580, Medium 620 or Heavy 760.

```bash
python -m tools.clip_map.carlasc carlasc-light --source /path/to/Cartesian/Test --out maps/carla
```

## Verify and inventory

```bash
python -m tools.clip_map.assets inspect maps/waymo/*.wmap
python -m tools.clip_map.assets inspect maps/nuplan/*.wmap
```

The reader checks the file layout and timeline. The inventory reports a basename, SHA-256, byte count, dimensions, duration, tracks and scripted windows. Inspect a scene file before distribution. Zero scripted windows is valid for a recorded scene. KITTI-360 and CarlaSC have no track IDs. Inspect results separately for each dataset and preserve the source split.

If a hosted asset is unavailable, run its local recipe. For any subsequent Hugging Face release, maintain a separate inventory per dataset with the original source, version, terms, split, builder commit and hashes. Only stage explicitly cleared scenes. Keep caches, pickles, RGB, checkpoints and unrelated datasets out of the upload directory. No hosting or automatic upload is part of the builders.

### Local bundles for optional hosting

A scene can be built and used entirely offline once the source inputs are present. An inventory can also describe a subset distributed separately from the code. Keep one dataset, source version, split and builder revision per bundle. Record the revision used to **build** the scenes. If distributing from Hugging Face, keep the dataset card and terms alongside the bundle folder, outside the verified directory.

For example, after the full nuScenes build above, select one scene. Set `SOURCE_VERSION` to the exact source releases used and `TERMS` to the applicable terms or links covering all sources. Set `BUILDER_REV` to the builder's Git commit, e.g. with `export BUILDER_REV=$(git rev-parse HEAD)` for a clean checkout used for this build.

```bash
python -m tools.clip_map.bundle stage --dataset nuscenes --split val \
  --source "${SOURCE_VERSION:?set the input versions}" \
  --terms "${TERMS:?set the source terms}" --revision "${BUILDER_REV:?set the revision}" \
  --out maps/bundles/nuscenes-val maps/val/scene-0092.wmap
python -m tools.clip_map.bundle verify maps/bundles/nuscenes-val
```

The new folder contains the named scenes and `inventory.json`. Add more filenames explicitly for a larger subset. Dataset keys are `nuscenes`, `waymo`, `nuplan`, `kitti360`, `pandaset` and `carlasc`. Staging rejects duplicate names, mismatched prefixes, symbolic link inputs and existing destinations. Verification checks for missing or extra entries, then re-reads each scene and compares its metadata and digest against the inventory. A recipient can run the same verification command on a downloaded folder. Use a trusted copy of the inventory for integrity checks.

The tool cannot establish rights or validate provenance. Review the original terms for each source, including the annotations used to construct tracks, before distributing selected scenes. Keep any dataset that cannot be redistributed local and point users to its build recipe. A hosted subset may be too small to reproduce the paper. Run the full validation build for Bench.

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| nuScenes token missing | Check the release and split, then locate `GTS/scene-XXXX/<token>/labels.npz`. Keep the full sample sequence. |
| Scenes differ after changing labels | Regenerate the index in a fresh directory, rebuild the archives and choose a clean output directory. Check split, depth and code revision. |
| Waymo missing frame or info index | Check that the validation scene ID, zero-based frame numbers and box metadata refer to the same sequence. Keep all 10 Hz frames through the last required keyframe. |
| nuPlan broken sample chain | Use a contiguous range inside one log. Check the previous and next tokens, OCC file stems and microsecond timestamps. |
| Memory pressure | Start with one validation scene and one worker. Increase parallelism after checking memory usage. |
| Fewer than 150 scenes in Bench | Count the 16-layer `scene-*.wmap` files, verify their split and inspect each. Use a smaller `--n-scenes` only for a smoke test. |
