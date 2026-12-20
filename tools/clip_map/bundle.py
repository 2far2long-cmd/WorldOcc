"""Stage selected occupancy scenes locally or verify a downloaded directory. No network I/O."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from .assets import inspect


PREFIX = dict(nuscenes="scene-", waymo="waymo-", nuplan="nuplan-",
              kitti360="kitti-", pandaset="pandaset-", carlasc="carlasc-")
INDEX = "inventory.json"


def validate_names(dataset, names):
    if not names or len(names) != len(set(names)):
        raise ValueError("Supply a nonempty list of unique scene files")
    for name in names:
        if not re.fullmatch(PREFIX[dataset] + r"[a-zA-Z0-9_-]+\.wmap", name):
            raise ValueError(f"Unexpected {dataset} scene name: {name}")


def verify(root):
    manifest = json.loads((root / INDEX).read_text())
    rows = manifest["maps"]
    names = [item["file"] for item in rows]
    validate_names(manifest["dataset"], names)
    if {p.name for p in root.iterdir()} != set(names) | {INDEX}:
        raise ValueError("Missing or extra bundle files")
    for item in rows:
        p = root / item["file"]
        if p.is_symlink() or not p.is_file() or inspect(p) != item:
            raise ValueError(f"Scene differs from inventory: {p.name}")
    return len(names)


def stage(files, dest, dataset, split, source, terms, revision):
    validate_names(dataset, [p.name for p in files])
    if not all(v.strip() for v in (split, source, terms, revision)):
        raise ValueError("Missing provenance")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp) / "bundle"
        root.mkdir()
        rows = []
        for path in sorted(files, key=lambda p: p.name):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Expected a regular file: {path}")
            target = root / path.name
            shutil.copyfile(path, target)
            rows.append(inspect(target))
        inventory = dict(asset_type="reconstructed_3d_occupancy_scene",
                         dataset=dataset, split=split, source=source, terms=terms,
                         builder_revision=revision, maps=rows)
        (root / INDEX).write_text(json.dumps(inventory, indent=2) + "\n")
        n = verify(root)
        os.rename(root, dest)
        return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("stage")
    create.add_argument("--dataset", required=True, choices=PREFIX)
    for key in ("split", "source", "terms", "revision"):
        create.add_argument("--" + key, required=True)
    create.add_argument("--out", type=Path, required=True)
    create.add_argument("files", type=Path, nargs="+")
    sub.add_parser("verify").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "stage":
        count = stage(args.files, args.out, args.dataset, args.split,
                      args.source, args.terms, args.revision)
    else:
        count = verify(args.directory)
    print(f"Verified {count} scenes")


if __name__ == "__main__":
    main()
