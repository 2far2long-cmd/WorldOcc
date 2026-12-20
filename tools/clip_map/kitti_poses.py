"""Join local SSCBench label indices to the KITTI-360 cam0_to_world.txt table."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poses', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--first-local', type=int, required=True)
    parser.add_argument('--first-global', type=int, required=True)
    args = parser.parse_args()
    rows = np.loadtxt(args.poses, ndmin=2)
    poses = {int(row[0]): row[1:].reshape(4, 4) for row in rows}
    items = []
    for i in range(40):
        local, token = args.first_local+5*i, args.first_global+5*i
        path = args.root/'voxels'/f'{local:06d}.label'
        if not path.is_file():
            raise FileNotFoundError(path)
        if token not in poses:
            raise ValueError(f'Missing cam0 pose {token}. Verify frame numbering.')
        items.append(dict(local=local, token=token, cam0_to_world=poses[token].tolist()))
    with (args.root/'poses.json').open('x') as f:
        json.dump(items, f)


if __name__ == '__main__':
    main()
