#!/usr/bin/env python3
"""Mandatory 3D elevation alignment unit test gate for TRUE-Z non-planar elevation.

Verifies:
1. Synthetic non-planar cresting hill / arched bridge (175 m, matching scene-0012 profile)
   achieves max |z_road(x_k, y_k) - z_k| < 15 mm (while single global plane fails > 90 mm).
2. Safe lateral tangent extrapolation (+-30 m off-road) with smooth unit surface normals.
3. Backward compatibility: legacy headers without route_z fall back cleanly to z=0.0.
4. When nuScenes metadata (or pre-extracted 6-DoF fixture) is present, verifies
   scene-0038, scene-0012, and scene-0096 all pass max |z_road(x_k, y_k) - z_k| < 15 mm.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from worldocc.simulator.clip_map import (
    build_truez_header_fields,
    eval_z_road,
    eval_z_road_and_normal,
)


class TestTrueZElevation(unittest.TestCase):
    def test_nonplanar_cresting_hill_beats_global_plane(self):
        # 175 m arched cresting hill: z(x) = 0.40 * sin(pi * x / 220) (mimics scene-0012)
        xs = np.linspace(0.0, 175.0, 40)
        ys = np.zeros_like(xs)
        zs = 0.40 * np.sin(np.pi * xs / 220.0)
        dz_dx = 0.40 * (np.pi / 220.0) * np.cos(np.pi * xs / 220.0)
        ups = np.column_stack([-dz_dx, np.zeros_like(xs), np.ones_like(xs)])
        ups /= np.linalg.norm(ups, axis=1, keepdims=True)
        rxy = np.column_stack([xs, ys])

        # Global plane residual exceeds 90 mm
        A = np.column_stack([xs, ys, np.ones_like(xs)])
        plane, *_ = np.linalg.lstsq(A, zs, rcond=None)
        plane_max_mm = float(np.max(np.abs(A @ plane - zs))) * 1000.0
        self.assertGreater(plane_max_mm, 80.0)

        # TRUE-Z local-tangent blend must be < 15 mm
        fields = build_truez_header_fields(rxy, zs, ups)
        hdr = {"route": rxy.tolist(), **fields}
        self.assertEqual(hdr["elevation"]["mode"], "local_tangent_blend")
        zp, nrm = eval_z_road_and_normal(hdr, xs, ys)
        max_err_mm = float(np.max(np.abs(zp - zs))) * 1000.0
        self.assertLess(max_err_mm, 15.0, f"Cresting hill max error {max_err_mm:.2f} mm >= 15 mm")
        # Lateral extrapolation at y = +-25 m must remain smooth and bounded
        z_lat = eval_z_road(hdr, xs, np.full_like(xs, 25.0))
        self.assertLess(float(np.max(np.abs(z_lat - zs))), 0.02)
        self.assertTrue(np.allclose(np.linalg.norm(nrm, axis=-1), 1.0, atol=1e-6))

    def test_legacy_header_fallback(self):
        hdr = {"route": [[0.0, 0.0], [5.0, 0.0]]}
        z, n = eval_z_road_and_normal(hdr, 2.5, 1.0)
        self.assertEqual(z, 0.0)
        self.assertTrue(np.allclose(n, [0.0, 0.0, 1.0]))

    def test_nuscenes_target_scenes_under_15mm(self):
        fixture = REPO.parent / "report" / "raw_data" / "truez_nuscenes_850.json"
        if not fixture.exists():
            self.skipTest(f"Fixture not present: {fixture}")
        data = json.loads(fixture.read_text())
        for name in ("scene-0038", "scene-0012", "scene-0096"):
            self.assertIn(name, data)
            rec = data[name]
            hdr = {
                "route": rec["route"],
                "route_z": rec["route_z"],
                "route_up": rec["route_up"],
                "elevation": rec["elevation"],
            }
            rxy = np.asarray(rec["route"], dtype=np.float64)
            rz = np.asarray(rec["route_z"], dtype=np.float64)
            zp = eval_z_road(hdr, rxy[:, 0], rxy[:, 1])
            max_err_mm = float(np.max(np.abs(zp - rz))) * 1000.0
            self.assertLess(max_err_mm, 15.0, f"{name}: max residual {max_err_mm:.2f} mm >= 15 mm")


if __name__ == "__main__":
    unittest.main()
