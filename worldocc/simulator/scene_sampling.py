import math

import numpy as np

_CLASSES = dict(bicycle=2, bus=3, car=4, construction_vehicle=5, motorcycle=6,
                pedestrian=7, trailer=9, truck=10)


def _boxes(info):
    # LiDAR boxes use length, width, height and heading about z.
    sensor = np.asarray(info['ego_from_sensor'])
    for token, box, name in zip(info['instance_tokens'], info['gt_boxes'], info['gt_names']):
        cls = _CLASSES.get(name)
        if cls is None:
            continue
        x, y = sensor[:2, :2] @ box[:2] + sensor[:2, 3]
        token = token.decode() if isinstance(token, bytes) else str(token)
        yield token, (x, y, box[6] - math.pi / 2, box[4], box[3], cls)
