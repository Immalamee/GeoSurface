import unittest
from pathlib import Path

import numpy as np

from geosurface_plugin.grid_data import GridHeader
from geosurface_plugin.spatial_alignment_guard import measure_spatial_artifacts, smooth_correction
from geosurface_plugin.surface_alignment import (
    AlignmentSettings, AlignmentSurface, PairModel, _align_arrays, _build_pair_models,
    _reference_gap_field,
    _spatial_candidate_numeric_checks,
)


class SpatialGuardTests(unittest.TestCase):
    def test_a_regional_plane_is_not_a_directional_stripe(self):
        y,x=np.indices((128,128));before=(.03*x+.01*y).astype('f')
        after=(before+.17*x-.11*y).astype('f')
        m=measure_spatial_artifacts(before,after,np.ones(before.shape,bool),50)
        self.assertEqual(m['directional_tiles'],0)
        self.assertEqual(m['stripe_ratio'],1.)

    def setUp(self):
        n = 128
        self.y, self.x = np.mgrid[:n, :n]
        self.before = (0.03 * self.x + 0.015 * self.y + 2 * np.sin(self.x / 30)).astype(np.float32)
        self.known = self.x < 30
        self.fan = (0.8 * np.sin(50 * np.arctan2(self.y - 15, self.x - 15))
                    * np.clip((self.x - 30) / 70, 0, 1)).astype(np.float32)

    def test_fan_detected_and_correction_smoothed_without_touching_known(self):
        bad = measure_spatial_artifacts(self.before, self.before + self.fan, ~self.known, 12)
        self.assertGreater(bad["gradient_artifact_area"], 0.01)
        self.assertGreater(bad["stripe_ratio"], 1.10)
        repaired = smooth_correction(self.before, self.before + self.fan, self.known,
                                     np.zeros_like(self.before), 16, 1.0)
        fixed = measure_spatial_artifacts(self.before, repaired, ~self.known, 12)
        self.assertLess(fixed["gradient_artifact_area"], bad["gradient_artifact_area"])
        self.assertLess(fixed["new_directional_energy"], bad["new_directional_energy"])
        np.testing.assert_array_equal(repaired[self.known], self.before[self.known])

    def test_smooth_change_is_not_a_stripe(self):
        smooth = 0.4 * np.exp(-((self.x - 80)**2 + (self.y - 60)**2) / 500)
        diag = measure_spatial_artifacts(self.before, self.before + smooth, ~self.known, 12)
        self.assertLess(diag["stripe_ratio"], 1.10)
        self.assertEqual(diag["gradient_artifact_area"], 0)

    def test_repair_uses_closure_budget_not_old_graph_budget(self):
        before = dict(soft_anomalies=1000, extreme_thickness=100)
        after = dict(crossings=0, floor_violations=0, soft_anomalies=100,
                     extreme_thickness=10, max_normalized_p95_correction=0.3992)
        checks = _spatial_candidate_numeric_checks(after, before, 20, 100, True, True,
                                                    AlignmentSettings())
        self.assertTrue(all(checks.values()), checks)

    def test_remote_target_preserves_regional_thickness_trend(self):
        n = 160
        y, x = np.mgrid[:n, :n]
        known = x < 35
        gap = (20 + .06 * x + .3 * np.sin(y / 30)).astype(np.float32)
        header = GridHeader(n, n, 0, n-1, 0, n-1)
        surfaces = []
        for i, z in enumerate([np.zeros_like(gap), gap]):
            surfaces.append(AlignmentSurface(str(i), str(i), header, Path("unused"), None, None,
                              z, None, z.copy(), known.copy(), np.ones_like(gap), 10.0, float(np.median(z))))
        pair = PairModel(0, 1, "0", "1", "0", "1", True, "known", 1.0,
                         int(np.count_nonzero(known)), 0.3, 10., 21., 40., 60., 0)
        target, _, source = _reference_gap_field(gap, *surfaces, pair, AlignmentSettings())
        self.assertIn("regional_stage1_context", source)
        self.assertLess(abs(float(np.median(target[:, -20:])) - float(np.median(gap[:, -20:]))), 0.5)
        self.assertGreater(float(np.median(target[:, -20:])), float(np.median(target[:, :20])) + 5.0)

    def test_alignment_rejects_rays_as_ready(self):
        n = 96
        y, x = np.mgrid[:n, :n]
        known = x < 26
        base = (100 + .1*x + .04*y + 3*np.sin(y/25)).astype(np.float32)
        gap = 20 + 2*np.sin(y/17)
        fan = 6 * np.sin(50*np.arctan2(y-12, x-10)) * np.clip((x-26)/60, 0, 1)
        values = [base, (base + gap + fan).astype(np.float32)]
        header = GridHeader(n, n, 0, n-1, 0, n-1)
        surfaces = []
        for i, z in enumerate(values):
            surfaces.append(AlignmentSurface(str(i), str(i), header, Path("unused"), None, None,
                              z, None, z.copy(), known.copy(), np.where(known, 1, .5).astype(np.float32),
                              float(np.percentile(z, 95) - np.percentile(z, 5)), float(np.median(z))))
        cfg = AlignmentSettings(iterations=2, min_relation_overlap=50, geometry_preserving_mode=False)
        result, report, _ = _align_arrays(surfaces, _build_pair_models(surfaces, cfg), cfg,
                                         progress=lambda *args: None, log=lambda *args: None)
        self.assertEqual(report["closure_gate"]["status"], "BLOCKED_STAGE_2")
        self.assertFalse(report['closure_gate']['passed'])
        for z, surface in zip(result, surfaces):
            np.testing.assert_array_equal(z, surface.values)
        for z, surface in zip(result, surfaces):
            np.testing.assert_array_equal(z[known], surface.known_values[known])

    def test_hard_gap_repair_preserves_unaffected_texture_and_known_values(self):
        n = 96
        y, x = np.mgrid[:n, :n]
        texture = (2*np.sin(x/9) + np.sin(y/7)).astype(np.float32)
        known = x < 27
        header = GridHeader(n, n, 0, n-1, 0, n-1)
        z0 = (100 + texture).astype(np.float32)
        z1 = (z0 + 20 + 0.3*np.sin(y/12)).astype(np.float32)
        z2 = (z1 + 22 + 0.3*np.sin(x/10)).astype(np.float32)
        z2[40:50, 70:82] += 40
        surfaces = [AlignmentSurface(str(i), str(i), header, Path('unused'), None, None,
                    z, None, z.copy(), known.copy(), np.where(known, 1., .5).astype(np.float32),
                    50., float(np.median(z))) for i,z in enumerate((z0,z1,z2))]
        settings = AlignmentSettings(min_relation_overlap=50)
        pairs = [PairModel(i,i+1,str(i),str(i+1),str(i),str(i+1),True,'test',1.,n*n,
                  .3,10.,21.,30.,35.,0) for i in range(2)]
        result, report, _ = _align_arrays(surfaces, pairs, settings)
        self.assertTrue(report['closure_gate']['hard_repair_passed'])
        self.assertEqual(report['after']['extreme_thickness'], 0)
        self.assertEqual(report['after']['crossings'], 0)
        for output, surface in zip(result, surfaces):
            np.testing.assert_array_equal(output[known], surface.values[known])
            np.testing.assert_array_equal(output[55:65, 35:50], surface.values[55:65, 35:50])


if __name__ == "__main__":
    unittest.main()
