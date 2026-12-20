import os
import numpy as np
from ..builder import PIPELINES


@PIPELINES.register_module()
class LoadPairedLatentToken(object):
    """Load static and dynamic tokens from disk for paired training.

    Expects `results` to contain `scene_name` and `sample_idx` (set by
    the dataset's `get_data_info`).

    Args:
        static_data_path (str): Directory containing static tokens in
            ``{scene}/{sample_idx}.npz`` format.
        dynamic_data_path (str): Directory containing dynamic tokens.
    """

    def __init__(self, static_data_path, dynamic_data_path):
        self.static_data_path = static_data_path
        self.dynamic_data_path = dynamic_data_path

    def __call__(self, results):
        scene_name = results['scene_name']
        sample_idx = results['sample_idx']

        # Static token
        static_path = os.path.join(
            self.static_data_path, str(scene_name), f'{sample_idx}.npz')
        if os.path.exists(static_path):
            static_token = np.load(static_path)['token']
        else:
            static_token = np.zeros((128, 50, 50), dtype=np.float32)

        # Dynamic token
        dynamic_path = os.path.join(
            self.dynamic_data_path, str(scene_name), f'{sample_idx}.npz')
        if os.path.exists(dynamic_path):
            dynamic_token = np.load(dynamic_path)['token']
        else:
            dynamic_token = np.zeros((128, 50, 50), dtype=np.float32)

        results['static_token'] = static_token
        results['dynamic_token'] = dynamic_token
        return results
