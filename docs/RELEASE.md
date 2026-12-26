# Release & Verification Summary

| Component | Status |
| --- | --- |
| Crossing example | Verified offline synthetic scene with sub-decision contact detection |
| Scene builders | Verified sample conversions across all six [input families](DATA.md) |
| nuScenes assets | 6,019 samples and 150 reconstructed scenes verified against the evaluation inventory |
| WorldOcc-Bench | Recorded, Normal (BC), and Adversarial (PPO) closed-loop evaluation supported |

## Environment & Integrity Checks

- Verified CPU stack on Python 3.12 (NumPy, SciPy, Numba, Shapely) with all unit tests in [INSTALL.md](INSTALL.md) passing, and both crossing outcomes and single-scene GT-Following verified.
- Verified SHA-256 digests for all four Hugging Face scene archives and all 405 `.wmap` scene files.

Run `python tools/check_release.py` to verify the source inventory and `python tools/check_release.py --for-publication` to check release readiness.
