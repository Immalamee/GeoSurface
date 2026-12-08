import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from geosurface_plugin.grid_data import GridHeader, scan_grids, write_grd
from geosurface_plugin.reconstruction_engine import SurfaceData, _assess_stage1_topology, _project_stratigraphy
from geosurface_plugin.stage1_ray_guard import boundary_ray_score
from geosurface_plugin.interval_correction_guard import regularize_interval_correction
from geosurface_plugin.surface_alignment import (AlignmentSettings, AlignmentSurface, PairModel,
    _adaptive_gap_field, _align_arrays, _preflight_pair_topology, run_alignment)


class V14BoundaryTests(unittest.TestCase):
    def test_prediction_only_does_not_flatten_crossing(self):
        n = 80
        known = np.broadcast_to(np.arange(n)[None, :] < 30, (n, n)).copy()
        header = GridHeader(n, n, 0, n-1, 0, n-1)
        top = np.zeros((n, n), np.float32)
        bottom = np.full((n, n), 20, np.float32)
        forecast = bottom.copy()
        forecast[:, 30:] = -12
        surfaces = [SurfaceData(str(i), str(i), Path('unused'), i, header, z, known, 10., 20.*i)
                    for i, z in enumerate((top, bottom))]
        outputs = [top.copy(), forecast.copy()]
        result, diag = _project_stratigraphy(outputs, surfaces, False)
        self.assertEqual(diag['status'], 'PREDICTION_ONLY_TOPOLOGY_PENDING')
        self.assertGreater(diag['crossings_before'], 0)
        self.assertTrue(diag['relations'][0]['active'])
        np.testing.assert_array_equal(result[1], forecast)

    def test_stage1_blocks_large_crossing_area_before_stage2(self):
        n = 100
        known = np.broadcast_to(np.arange(n)[None, :] < 25, (n,n)).copy()
        header = GridHeader(n,n,0,n-1,0,n-1)
        surfaces = [SurfaceData(str(i),str(i),Path('unused'),i,header,
                    np.full((n,n),20*i,np.float32),known,10.,20.*i) for i in range(2)]
        lower = surfaces[1].values.copy()
        lower[:,55:75] = -5
        rows = [{'active':True,'upper_index':0,'lower_index':1,
                 'upper':'0','lower':'1','gap_floor':.3}]
        gate = _assess_stage1_topology([surfaces[0].values,lower],surfaces,rows)
        self.assertFalse(gate['passed'])
        self.assertGreater(gate['crossing_fraction'],.20)

    def test_ray_detector_separates_fan_from_smooth_trend(self):
        y, x = np.mgrid[:256, :256]
        known = x < 30
        smooth = 20 + .03*x + .005*y + 2*np.sin(y/55)
        fan = 7*np.sin(65*np.arctan2(y-128, x-10))*np.clip((x-30)/150, 0, 1)
        self.assertLess(boundary_ray_score(smooth.astype('f'), known, 400)['ray_fraction'], .20)
        self.assertGreater(boundary_ray_score((smooth+fan).astype('f'), known, 400)['ray_fraction'], .20)
        self.assertFalse(boundary_ray_score(smooth.astype('f'), known, 400)['localized_fan_detected'])
        self.assertTrue(boundary_ray_score((smooth+fan).astype('f'), known, 400)['localized_fan_detected'])

    def test_interval_routing_transition_is_spatially_blended(self):
        n = 128
        known = np.broadcast_to(np.arange(n)[None,:] < 20,(n,n)).copy()
        indices = np.flatnonzero(~known)
        raw = np.where(np.unravel_index(indices,known.shape)[1] < 75, 0, 20).astype(np.float32)
        softened, sigma = regularize_interval_correction(raw, indices, known)
        field = np.zeros((n,n),np.float32)
        field.ravel()[indices] = softened
        self.assertGreaterEqual(sigma,3)
        self.assertLess(float(np.max(np.abs(np.diff(field[64,65:85])))), 20)
        self.assertTrue(np.all(field[known] == 0))

    def test_rational_tail_keeps_deep_crossings_distinct(self):
        n = 96
        known = np.broadcast_to(np.arange(n)[None, :] < 25, (n,n)).copy()
        gap = np.full((n,n), 20, np.float32)
        gap[42:50, 65:73] = np.linspace(-40, -5, 8)[None,:]
        header = GridHeader(n,n,0,n-1,0,n-1)
        surfaces = [AlignmentSurface(str(i), str(i), header, Path('unused'), None, None,
                    z, None, z.copy(), known, np.ones_like(gap), 40., 20.*i)
                    for i,z in enumerate((np.zeros_like(gap),gap))]
        pair = PairModel(0,1,'0','1','0','1',True,'test',1.,n*n,.3,10.,20.,30.,35.,0)
        desired, bound = _adaptive_gap_field(gap, *surfaces, pair, AlignmentSettings())
        self.assertTrue(np.all(desired[42:50,65:73] > bound[42:50,65:73]))
        self.assertTrue(np.all(np.diff(desired[44,65:73]) > 0))
        np.testing.assert_array_equal(desired[60:70,35:45], gap[60:70,35:45])

    def test_scanner_lists_truncated_grd(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            write_grd(path/'valid.grd', GridHeader(8,8,0,7,0,7), np.ones((8,8),np.float32))
            (path/'broken.grd').write_text('DSAA\n8 8\n0 7\n0 7\n0 1\n1 2\n', encoding='ascii')
            invalid = []
            rows = scan_grids(path, invalid=invalid)
            self.assertEqual(len(rows), 1)
            self.assertEqual(invalid[0]['name'], 'broken.grd')

    def test_severe_stage1_stack_blocked_by_stage2_even_with_old_ready_flag(self):
        n = 100
        known = np.broadcast_to(np.arange(n)[None,:] < 25,(n,n)).copy()
        upper = np.zeros((n,n),np.float32)
        lower = np.full((n,n),20,np.float32)
        lower[:,55:75] = -5
        header = GridHeader(n,n,0,n-1,0,n-1)
        surfaces = [AlignmentSurface(str(i),str(i),header,Path('unused'),None,None,
                    z,None,z.copy(),known,np.ones_like(z),30.,20.*i)
                    for i,z in enumerate((upper,lower))]
        pair = PairModel(0,1,'0','1','0','1',True,'test',1.,2500,.3,10,20,30,35,0)
        self.assertFalse(_preflight_pair_topology(surfaces,[pair])['passed'])

    def test_rejected_fan_reports_candidate_and_tries_spatial_repairs(self):
        n = 128
        y,x = np.mgrid[:n,:n]
        known = x < 30
        upper = (100+.1*x+.05*y).astype(np.float32)
        fan = 40*np.sin(37*np.arctan2(y-64,x-15))*np.clip((x-30)/65,0,1)
        lower = (upper+20+fan).astype(np.float32)
        header = GridHeader(n,n,0,n-1,0,n-1)
        surfaces = [AlignmentSurface(str(i),str(i),header,Path('unused'),None,None,
                    z,None,z.copy(),known.copy(),np.ones_like(z),50.,float(np.median(z)))
                    for i,z in enumerate((upper,lower))]
        pair = PairModel(0,1,'0','1','0','1',True,'test',1.,3000,.3,10,20,30,35,0)
        result, diag, _ = _align_arrays(surfaces,[pair],AlignmentSettings(hard_projection_sweeps=12),
                                        progress=lambda *args:None,log=lambda *args:None)
        self.assertGreater(diag['before']['crossings'],0)
        self.assertGreaterEqual(len(diag['candidate_diagnostics']['trials']),2)
        self.assertEqual(diag['candidate_diagnostics']['trials'][0]['crossings'],0)
        if not diag['applied']:
            self.assertEqual(diag['closure_gate']['status'],'BLOCKED_STAGE_2')
            for output, surface in zip(result,surfaces):
                np.testing.assert_array_equal(output,surface.values)

    def test_stage2_refuses_stage1_ray_veto(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = GridHeader(8,8,0,7,0,7)
            rows = []
            for i in range(2):
                grid = root/f'{i}.grd'
                write_grd(grid, header, np.full((8,8), 20*i, np.float32))
                rows.append({'surface_id':str(i),'title':str(i),'completed_map':str(grid)})
            (root/'quality_report.json').write_text(json.dumps({
                'surfaces':rows, 'spatial_acceptance':{'ready_for_stage_2':False,
                'reason':'BLOCKED_BOUNDARY_RAYS'}}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'BLOCKED_BOUNDARY_RAYS'):
                run_alignment(root, root/'stage2')
            self.assertFalse((root/'stage2').exists())


if __name__ == '__main__':
    unittest.main()
