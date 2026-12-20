# Contributing

Use the synthetic tests in [the installation guide](docs/INSTALL.md) for offline development. For changes to sampling, include an equality test against the reference renderer. For evaluation changes, describe the split, scene selection, policy inputs, tick rate and termination rule. Keep private data, credentials and checkpoints out of commits.

For a source release, stage the intended source files, run `python tools/update_manifest.py`, stage `release/manifest.json` and run `python tools/check_release.py`. The inventory covers source files, excluding itself.
