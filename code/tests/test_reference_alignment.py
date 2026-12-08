import unittest,tempfile,json
from pathlib import Path
import numpy as np
from test_final_alignment import stack,solve
from geosurface_plugin.local_stack_alignment import interval_metrics,assess,project,_project_dense
from geosurface_plugin.surface_alignment import AlignmentSettings,_preflight_pair_topology,_pair_reference
from geosurface_plugin.stage1_ray_guard import assess_stage1_rays
from geosurface_plugin.comparison_gallery import save_comparison


class ReferenceAlignmentTests(unittest.TestCase):
    def test_reviewed_bounds_include_observed_tail_but_honour_geologist_limits(self):
        rows,_=stack(2);known=rows[0].known_mask
        rows[1].known_values[3,3]=rows[0].known_values[3,3]+80.
        rows[1].values[3,3]=rows[1].known_values[3,3]
        relation=dict(gap_floor=1.,gap_ceiling=35.)
        strict=_pair_reference(*rows,AlignmentSettings(),relation)
        reviewed=_pair_reference(*rows,AlignmentSettings(reference_reviewed=True),relation)
        self.assertEqual(strict.ceiling,35.)
        self.assertEqual(reviewed.statistical_ceiling,35.)
        self.assertEqual(reviewed.ceiling,116.)
        relation['bounds_authority']='geologist'
        reviewed=_pair_reference(*rows,AlignmentSettings(reference_reviewed=True),relation)
        self.assertEqual(reviewed.ceiling,35.)
        self.assertEqual(reviewed.bounds_authority,'geologist')

    def test_compact_projection_matches_dense_with_fixed_samples_and_variable_bounds(self):
        rng=np.random.default_rng(4705)
        for n in (2,4,9):
            rows,pairs=stack(n,shape=(18,23))
            values=np.stack([s.values for s in rows]).astype('d')
            values[:,4:8,12:15]+=rng.normal(0,25,(n,4,3))
            mobility=rng.uniform(.2,2,values.shape)
            mobility[:,0:3]=0;mobility[0,:,0:4]=0
            bounds=[(np.full(values.shape[1:],1.),np.full(values.shape[1:],35.)) for p in pairs]
            a,_=project(values,mobility,pairs,bounds,500)
            b,_=_project_dense(values,mobility,pairs,bounds,500)
            np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
            np.testing.assert_array_equal(a[:,10:,18:],values[:,10:,18:])

    def test_float32_roundoff_is_not_a_thickness_violation_or_repair_trigger(self):
        rows,pairs=stack(2,offset=8200.)
        rows[1].values=(rows[0].values.astype('d')+.3).astype('f')
        for s in rows:s.known_values[s.known_mask]=s.values[s.known_mask]
        pairs[0].floor=.3;pairs[0].ceiling=1.;pairs[0].median=.3
        counts=interval_metrics([s.values for s in rows],rows,pairs)[0]
        self.assertEqual(counts['floor_violations'],0)
        out,diag=solve(rows,pairs)
        self.assertTrue(diag['closure_gate']['passed'],diag)
        self.assertTrue(diag['no_alignment_required'])
        for a,s in zip(out,rows):np.testing.assert_array_equal(a,s.values)
        rows[1].values[40,60]=rows[0].values[40,60]+.25
        counts=interval_metrics([s.values for s in rows],rows,pairs)[0]
        self.assertEqual(counts['floor_violations'],1)

    def test_preflight_counts_negative_power_not_positive_thin_intervals(self):
        rows,pairs=stack(2)
        rows[1].values[:]=rows[0].values+.5
        self.assertTrue(_preflight_pair_topology(rows,pairs)['passed'])
        rows[1].values[:]=rows[0].values-1.
        self.assertFalse(_preflight_pair_topology(rows,pairs)['passed'])

    def test_reviewed_reference_cannot_allow_new_fan(self):
        rows,pairs=stack(2,shape=(256,256))
        base=[s.values for s in rows]
        rel=[dict(active=True,upper_index=0,lower_index=1,upper='a',lower='b')]
        rays=assess_stage1_rays(base,[s.known_mask for s in rows],rel,(100.,100.))
        y,x=np.indices(base[0].shape)
        fan=7*np.sin(65*np.arctan2(y-128,x-10))*np.clip((x-18)/150,0,1)
        candidate=[base[0].copy(),(base[1]+fan).astype('f')]
        _,checks,_,_,_=assess(base,candidate,rows,pairs,AlignmentSettings(reference_reviewed=True),rays)
        self.assertFalse(checks['reviewed_reference_ray_nonregression'])

    def test_reviewed_noop_keeps_absolute_detector_warning(self):
        rows,pairs=stack(2,shape=(256,256));y,x=np.indices(rows[0].values.shape)
        fan=7*np.sin(65*np.arctan2(y-128,x-10))*np.clip((x-18)/150,0,1)
        rows[1].values+=fan.astype('f')
        rows[1].known_values[rows[1].known_mask]=rows[1].values[rows[1].known_mask]
        out,diag=solve(rows,pairs,reference_reviewed=True)
        self.assertTrue(diag['closure_gate']['passed'],diag)
        self.assertEqual(diag['closure_gate']['status'],'READY_FOR_STAGE_3_WITH_INPUT_WARNINGS')
        self.assertIn('reference_absolute_ray_detector_flags',[w['kind'] for w in diag['input_warnings']])
        for a,s in zip(out,rows):np.testing.assert_array_equal(a,s.values)

    def test_comparison_uses_full_arrays_shared_range_and_physical_coordinates(self):
        rows,_=stack(2,shape=(32,48),cell=(500,1000));a=rows[0].values;b=a.copy();b[30,45]+=123.
        with tempfile.TemporaryDirectory() as tmp:
            meta=save_comparison(Path(tmp)/'figure.png','Test',a,b,rows[0].header)
            self.assertEqual(meta['shape'],[32,48])
            self.assertEqual(meta['vmax'],float(b.max()))
            self.assertEqual(meta['changed_cells'],1)
            self.assertEqual(meta['origin'],'lower')
            self.assertEqual(meta['extent'],[-250.,23750.,-500.,31500.])
            self.assertGreater((Path(tmp)/'figure.png').stat().st_size,1000)


if __name__=='__main__':unittest.main()
