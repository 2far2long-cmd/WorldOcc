# Third-party sources and license scope

Status: source review in progress. This file records provenance; it does not
grant rights to any dependency, dataset or checkpoint. WorldOcc's own
contributions are MIT, copyright 2026 WorldOcc authors, as confirmed by the
authors. The inherited `Jimmy_Liao` MIT notice is retained verbatim in
`LICENSES/Legacy-repository-MIT.txt`. Existing upstream notices remain applicable.

| Component | Local scope | Upstream / current evidence | Remaining action |
| --- | --- | --- | --- |
| I2World (I²-World) | Legacy model/tokenizer support underlying the occupancy interface | Inherited source and repository MIT notice retained | Verify canonical source revision and file-level adaptation history |
| MMDetection3D / OpenMMLab | `mmdet3d/`, data-conversion helpers | [MMDetection3D](https://github.com/open-mmlab/mmdetection3d), Apache-2.0; existing source headers name OpenMMLab | Retain upstream license and inspect file-level notices/modifications |
| OccWorld | tokenizer files marked “Modified from OccWorld”; optional native planner | [OccWorld](https://github.com/wzzheng/OccWorld), Apache-2.0 | Map copied/adapted files to the actual source revision and preserve notices |
| HUGSIM | controller, iLQR and metric ports identified in source docstrings | [Official HUGSIM code](https://github.com/hyzhou404/HUGSIM), MIT; text retained in `LICENSES/HUGSIM-MIT.txt` | Verify the actual adapted source revision and nested nuPlan-derived code |
| nuPlan devkit | possible origin of iLQR solver utilities | Source origin must be checked against retained implementation | Do not assume HUGSIM's top-level terms cover every nested file |
| ST-P3 / BEV-Planner | planning metrics and planner adaptations | Source references in `worldocc/metrics/` and `worldocc/planners/` | Complete file-level attribution and license mapping |
| ResWorld / SSR / DiffusionDrive | adapted planner heads | Source explanations in planner modules | Verify copied code versus independent implementations and pin sources |
| Optional renderers / external models | renderer modules and third-party integrations | Separate upstream code/weights required | Excluded external repositories must be obtained separately under their own terms |

No third-party checkout, dataset or checkpoint is included in the minimal
export. Adapted code already inside WorldOcc still needs the file-level review
above; excluding `third_party/` does not eliminate those obligations.

See `LICENSES/upstream-provenance.json` for fetched license text hashes and
source URLs, when available. Public-release approval remains blocked until
the unresolved entries are reviewed. Optional dependencies are not covered
by a blanket MIT or Apache declaration for WorldOcc.
