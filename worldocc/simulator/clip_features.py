"""Navigation command from the recorded route."""
import numpy as np

def ego_mlp_command(gt_fut):
    """Official BEV-Planner driving command from the GT plan.

    The official converter labels the mode from the final LATERAL offset
    (``ego_fut_trajs[-1][1]`` in the x-forward / y-left frame) with a 2 m
    threshold: ``>= 2 -> [1,0,0]``, ``<= -2 -> [0,1,0]``, else ``[0,0,1]``."""
    lat = float(np.asarray(gt_fut)[-1, 1])
    if lat >= 2.0:
        return np.array([1, 0, 0], np.float32)
    if lat <= -2.0:
        return np.array([0, 1, 0], np.float32)
    return np.array([0, 0, 1], np.float32)
