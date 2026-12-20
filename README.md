# WorldOcc

**Counterfactual simulation and closed-loop planner evaluation in 3D occupancy**

[Paper](https://arxiv.org/abs/2611.36881) · [Project page](https://2far2long-cmd.github.io/page/) · [Drive in your browser](https://2far2long-cmd.github.io/WorldOcc-Drive/) · [Build scene assets](docs/DATA.md) · [Run Bench](docs/EVALUATION.md)

Cong Feng, Jiakai Wang, Haozheng Wang, Pu Feng, Xuesong Bai, Hui He, Xianglong Liu

What happens if the ego brakes earlier? How does a planner respond if a nearby driver changes course? WorldOcc reconstructs a static occupancy map from a recorded clip, places traffic on a shared clock and samples a new ego-centric observation at each driven pose. The planner acts at 2 Hz. Motion and contact checks run at 20 Hz.

### Try a crossing in under a minute

From the repository root, run the following in a Python environment.

```bash
python -m pip install numpy
python -m examples.clip_smoke
```

The same vehicle crosses the road twice. Coasting produces contact at 0.65 s, between two decisions. Braking avoids contact through the end of the three-second clip. The example uses a synthetic scene and needs no downloads beyond NumPy.

### Build and evaluate a scene

1. [Install the CPU stack](docs/INSTALL.md). CUDA is optional for basic rollouts.
2. [Build maps from local data](docs/DATA.md). The six adapters have different annotation requirements. Start with one scene.
3. [Run closed-loop evaluation](docs/EVALUATION.md) or supply a six-waypoint plan through [WorldOccBenchEnv](worldocc/simulator/clip_env.py).
4. [Check the model inventory](docs/MODELS.md) for learned planners and traffic policies.

### Scope

This code implements the **clip-v2** protocol. The original paper used a retired per-frame transition. Its tables and timing results describe that earlier implementation. This release does not reproduce those numbers. [Validation status](docs/RELEASE.md) distinguishes simulator tests, model integration and full evaluation.

Maps use observations from the full recording, including later frames. Recorded actors use logged motion. The scene has finite spatial support, and interventions cannot establish the ground truth of an unobserved outcome. Dynamic coverage depends on each dataset's annotations. This is an offline simulation benchmark.

### Citation and licensing

See [CITATION.cff](CITATION.cff) for the paper and authors. The [MIT license](LICENSE) covers WorldOcc contributions. [Third-party notices](THIRD_PARTY_NOTICES.md) describe adapted code. Dataset terms and model terms remain separate. No maps, sensor images, annotations or weights are bundled.
