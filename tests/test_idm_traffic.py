"""Unit tests for WorldOcc built-in traffic modes (Static, Recorded, IDM)."""
import unittest
import numpy as np

from worldocc.simulator.idm import (
    IDMParams,
    TRAFFIC_MODES,
    idm_acceleration,
    step_idm_along_path,
    strip_traffic_from_grid,
)


class TestIDMTraffic(unittest.TestCase):
    def test_modes_enumeration(self):
        self.assertEqual(TRAFFIC_MODES, ("static", "recorded", "idm"))

    def test_idm_free_road_accelerates_to_v0(self):
        p = IDMParams(v0=10.0)
        a_zero = idm_acceleration(0.0, None, None, p)
        a_cruise = idm_acceleration(10.0, None, None, p)
        self.assertAlmostEqual(a_zero, p.a_max, places=5)
        self.assertAlmostEqual(a_cruise, 0.0, places=5)

    def test_idm_brakes_for_stopped_lead_and_never_reverses(self):
        path = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
        arc = np.array([0.0, 100.0], dtype=np.float64)
        p = IDMParams(v0=10.0, s0=2.0)
        s, v = 0.0, 10.0
        # Stopped ego vehicle 25 m ahead (length 4.5 m)
        lead = [(25.0, 0.0, 0.0, 0.0, 4.5)]
        for _ in range(200):  # 10 s at 20 Hz
            s, v, x, y, yaw = step_idm_along_path(
                s, v, path, arc, dt=0.05, actor_length=4.5, obstacles=lead, params=p
            )
            self.assertGreaterEqual(v, 0.0, "IDM actor must never reverse")
            self.assertLess(x, 25.0 - 4.5, "IDM actor must stop behind lead vehicle")
        # Should settle near standstill with ~2 m bumper-to-bumper gap
        self.assertLess(v, 0.2)
        self.assertGreater(x, 15.0)

    def test_idm_ignores_rear_vehicle_no_reverse_pursuit(self):
        path = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
        arc = np.array([0.0, 100.0], dtype=np.float64)
        p = IDMParams(v0=10.0)
        # Vehicle behind actor at x = -10 m must be ignored
        behind = [(-10.0, 0.0, 0.0, 0.0, 4.5)]
        s, v, x, y, yaw = step_idm_along_path(
            10.0, 5.0, path, arc, dt=0.05, actor_length=4.5, obstacles=behind, params=p
        )
        self.assertGreater(v, 5.0)
        self.assertGreater(x, 10.0)


    def test_static_strip_erases_vehicles_and_infills_ground(self):
        g = np.full((10, 10, 12), 17, dtype=np.uint8)
        g[:, :, 1] = 11  # road
        # Parked car covering (5, 5) with occluded ground under it
        g[5, 5, 1] = 17
        g[5, 5, 2:5] = 4  # car
        clean = strip_traffic_from_grid(g)
        self.assertFalse(np.isin(clean, [2, 3, 4, 5, 6, 7, 9, 10]).any())
        self.assertEqual(int(clean[5, 5, 1]), 11)


if __name__ == "__main__":
    unittest.main()
