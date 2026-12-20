# Installation

Run the commands from a source checkout. Use a fresh environment for scene reconstruction and CPU evaluation. A tested combination is Python 3.9, NumPy 1.23.5, SciPy 1.10.1, Numba 0.60.0 and Shapely 2.0.7.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
python -m examples.clip_smoke
python -m pytest -q tools/test_bench.py tools/test_assets.py tools/test_clip_map.py
```

The synthetic tests run without data. Drive parity tests skip if their specific local scene fixtures are missing. [Asset preparation](DATA.md) explains optional provider dependencies. Run CLI modules from the source directory even when the library is installed.

## Learned planners and actor policies

For the optional CUDA stack, use a separate Linux environment. The research environment used Python 3.8, a PyTorch 2.0 series CUDA build, legacy MMCV-full 1.7, MMDetection 2.28 and MMSegmentation 0.30. Install a matching PyTorch, torchvision, MMCV-full and torch-scatter set for your CUDA runtime before running the following commands. Use the bundled modified mmdet3d package.

```bash
python -m pip install -r requirements/models.txt
python -m pip install -e .
python tools/check_release.py --runtime
```

The dependency files are direct requirements. A fresh Linux GPU installation is still to be validated. See [model requirements](MODELS.md).
