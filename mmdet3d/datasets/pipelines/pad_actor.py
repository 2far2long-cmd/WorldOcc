from ..builder import PIPELINES
import numpy as np


@PIPELINES.register_module()
class PadToMaxActor(object):
    def __init__(self, max_actor_num=48):
        self.max_actor_num = max_actor_num

    def __call__(self, results):
        max_n = self.max_actor_num
        actor_keys = [k for k in results if k.startswith('actor_')]
        if not actor_keys:
            return results

        num_actors = len(results[actor_keys[0]])
        n = min(num_actors, max_n)

        for key in actor_keys:
            arr = results[key]
            padded = np.zeros((max_n,) + arr.shape[1:], dtype=arr.dtype)
            padded[:n] = arr[:n]
            results[key] = padded

        return results
