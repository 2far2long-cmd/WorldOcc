import numpy as np
import os, warnings

from ..builder import PIPELINES


@PIPELINES.register_module()
class LoadRoadMask(object):
    """Load precomputed road masks for ALL frames as a stack [nf, 200, 200].

    Args:
        root_dir: Root directory containing road_mask.npz files.
                  The relative path ``<scene>/<token>/road_mask.npz`` is
                  resolved under this directory.
                  Default: ``data/nuscenes/road_masks``.
    """

    def __init__(self, root_dir='data/nuscenes/road_masks'):
        self.root_dir = root_dir

    def __call__(self, results):
        occ_paths = [results['occ_path']] + list(results.get('future_occ_path', []))
        masks = []
        for occ_path in occ_paths:
            if occ_path.startswith('./'):
                occ_path = occ_path[2:]
            gts_idx = occ_path.find('/gts/')
            if gts_idx >= 0:
                rel = occ_path[gts_idx + 5:]
            else:
                rel = occ_path
            full_path = os.path.join(self.root_dir, rel, 'road_mask.npz')
            if os.path.exists(full_path):
                mask = np.load(full_path)['mask']
            else:
                warnings.warn(f'road mask not found: {full_path}')
                mask = np.zeros((200, 200), dtype=bool)
            masks.append(mask)
        results['road_masks'] = np.stack(masks, axis=0)  # [nf, 200, 200]
        return results
