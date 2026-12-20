"""Inventory the staged release, excluding this inventory itself."""
import hashlib
import json
from pathlib import Path
import subprocess

MANIFEST = "release/manifest.json"


def files(root):
    if (root / ".git").exists():
        raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        return set(raw.decode().split("\0")) - {"", MANIFEST}
    return {p.relative_to(root).as_posix() for p in root.rglob("*")
            if (p.is_file() or p.is_symlink())
            and p.relative_to(root).as_posix() != MANIFEST
            and not {".pytest_cache", "__pycache__"}.intersection(p.parts)}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    subprocess.run(["git", "diff", "--quiet", "--", ".", ":(exclude)" + MANIFEST],
                   check=True, cwd=root)
    records = []
    for name in sorted(files(root)):
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(name)
        data = path.read_bytes()
        records.append(dict(path=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    (root / MANIFEST).write_text(json.dumps(dict(files=records), indent=2) + "\n")
