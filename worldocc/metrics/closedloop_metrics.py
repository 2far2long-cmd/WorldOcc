"""Comfort bounds and route projection shared by clip scoring."""
import numpy as np
from shapely.geometry import LineString, Point

# HUGSIM kinematic boundaries
BOUNDS = {
    'max_abs_lat_accel': 4.89,   # [m/s^2]
    'max_lon_accel': 2.40,       # [m/s^2]
    'min_lon_accel': -4.05,      # [m/s^2]
    'max_abs_yaw_accel': 1.93,   # [rad/s^2]
    'max_abs_lon_jerk': 8.37,    # [m/s^3]
    'max_abs_yaw_rate': 0.95,    # [rad/s]
}
SCORE_WEIGHTS = {'ttc': 5.0, 'c': 2.0}
TTC_HORIZONS = (0.5, 1.0)        # [s], HUGSIM
DT = 0.5                         # env frame period

def route_completion(end_xy, gt_route):
    """RC = driven-end progress along the GT route / route length (clamped 1)."""
    route = LineString(np.asarray(gt_route, dtype=np.float64))
    if route.length < 1e-6:
        return 1.0
    progress = route.project(Point(float(end_xy[0]), float(end_xy[1])))
    return min(float(progress) / route.length, 1.0)
