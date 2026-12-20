"""Pack local data, or validate a reconstructed occupancy scene and print its inventory."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from worldocc.simulator.clip_map import load_clip_map
from .build_bench import build_scene


def inspect(p):
    m = load_clip_map(p)
    if m.id != p.stem or not len(m.route) >= 2 or len(m.timeline) != m.period+1:
        raise ValueError("Inconsistent scene identity or timeline")
    return dict(file=p.name, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                shape=[*map(int, m.shape), m.depth], duration=m.period/20,
                tracks=len(m.meta.get("actors", [])), windows=len(m.meta.get("windows", [])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="kind", required=True)
    sub = subs.add_parser("inspect")
    sub.add_argument("files", type=Path, nargs="+")
    for kind in ("archive", "nuplan", "waymo"):
        sub = subs.add_parser(kind)
        sub.add_argument("--out", type=Path, required=True)
        if kind != "archive":
            sub.add_argument("--scene", type=int, required=True)
            sub.add_argument("--metadata", type=Path)
            sub.add_argument("--source", type=Path)
        if kind != "waymo":
            sub.add_argument("--archive", type=Path, required=kind == "archive")
        if kind == "nuplan":
            sub.add_argument("--start", type=int, default=0)
            sub.add_argument("--length", type=int, default=40)
        else:
            sub.add_argument("--depth", type=int, choices=[12, 16], default=12)
    a = parser.parse_args()
    if a.kind == "inspect":
        print(json.dumps([inspect(p) for p in a.files], indent=2))
        return
    if a.kind != "archive" and not 0 <= a.scene <= 999:
        parser.error("Scene number must be between 0 and 999")
    with TemporaryDirectory() as temp:
        path = getattr(a, 'archive', None)
        if path is None:
            if a.source is None or a.metadata is None:
                parser.error("Supply --source and --metadata")
            path = Path(temp) / f"{a.kind}-{a.scene:03d}.npz"
            if a.kind == "nuplan":
                from .nuplan import export
                export(a.metadata, a.source, a.start, a.length, path)
            else:
                from .waymo import export
                export(a.source, a.scene, a.metadata, path)
        if a.kind == "nuplan":
            from .nuplan import build
            name = f"nuplan-{a.scene:03d}"
            build(path, name, a.out)
        else:
            name = path.stem
            build_scene((path, a.out, a.depth))
        print(json.dumps(inspect(a.out / (name + '.wmap')), indent=2))


if __name__ == "__main__":
    main()
