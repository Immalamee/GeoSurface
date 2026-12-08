import unittest
import numpy as np
from geosurface_plugin.boundary_transition import cosine_weight, transition_stack, seam_metrics


class BoundaryTransitionTests(unittest.TestCase):
    def test_cosine_has_zero_endpoint_slopes(self):
        w = cosine_weight(np.array([0., 1e-4, 20-1e-4, 20., 30.]), 20.)
        self.assertEqual(w[0], 1.)
        self.assertEqual(w[3], 0.)
        self.assertEqual(w[4], 0.)
        self.assertLess(abs(w[1]-w[0])/1e-4, 1e-5)
        self.assertLess(abs(w[2]-w[3])/1e-4, 1e-5)

    def test_affine_continuation_removes_value_and_slope_seam(self):
        y,x=np.indices((80,110));known=x<40
        truth=(100+2*x+.3*y).astype('f')
        source=[np.where(known,truth,np.nan),np.where(known,truth+30,np.nan)]
        old=[np.where(known,truth,truth+80).astype('f'),np.where(known,truth+30,truth+120).astype('f')]
        out=transition_stack(old,source,width=24.)
        before=seam_metrics(old,source,(1,1));after=seam_metrics(out,source,(1,1))
        self.assertLess(after[0]['jump_p95_per_m'],before[0]['jump_p95_per_m']*.06)
        self.assertLess(float(np.max(np.abs(out[0][15:65,40]-truth[15:65,40]))),.7)
        self.assertTrue(np.all(out[1]-out[0]>0))

    def test_geometry_units_known_conflicts_and_far_field(self):
        y,x=np.indices((65,95));known=((x-35)/22)**2+((y-32)/20)**2<1
        truth=(20+.4*x+.2*y).astype('f')
        source=[np.where(known,truth,np.nan),np.where(known,truth+15,np.nan)]
        source[1][known&(x<20)]=source[0][known&(x<20)]-1
        old=[np.where(known,s,truth+offset).astype('f') for s,offset in zip(source,(40,70))]
        a=transition_stack(old,source,(100,250),4000)
        b=transition_stack(old,source,(1,2.5),40)
        for z,v,s in zip(a,b,source):
            np.testing.assert_array_equal(z[np.isfinite(s)],s[np.isfinite(s)])
            np.testing.assert_allclose(z,v,atol=1e-5)
        from scipy.ndimage import distance_transform_edt
        far=distance_transform_edt(~known,sampling=(250,100))>=4000
        np.testing.assert_array_equal(a[0][far],old[0][far])
        free=~known
        self.assertTrue(np.all((a[1]-a[0])[free]>0))

    def test_partial_anchors_and_multiple_layer_counts(self):
        y,x=np.indices((54,77))
        for n in (2,4,9):
            truth=[(100+x*.1+y*.05+i*20).astype('f') for i in range(n)]
            sources=[np.where(x<25+i%3,a,np.nan) for i,a in enumerate(truth)]
            values=[np.where(np.isfinite(s),s,a+5).astype('f') for s,a in zip(sources,truth)]
            out=transition_stack(values,sources,width=16)
            for z,s in zip(out,sources):np.testing.assert_array_equal(z[np.isfinite(s)],s[np.isfinite(s)])
            self.assertTrue(np.isfinite(out).all())
            self.assertTrue(np.all(np.diff(out,axis=0)>0))

    def test_internal_hole_and_no_input_mutation(self):
        y,x=np.indices((70,90));known=~((x>25)&(x<65)&(y>20)&(y<55))
        truth=(50+.2*x+.1*y).astype('f')
        sources=[np.where(known,truth,np.nan),np.where(known,truth+20,np.nan)]
        old=[np.where(known,s,truth+i*20+25).astype('f') for i,s in enumerate(sources)]
        copies=[a.copy() for a in old]
        out=transition_stack(old,sources,width=24)
        for a,b in zip(old,copies):np.testing.assert_array_equal(a,b)
        self.assertLess(np.mean(np.abs(out[0][~known]-truth[~known])),10.)

    def test_rejects_unordered_forecast_and_invalid_geometry(self):
        a=np.ones((12,16),np.float32);s=np.full_like(a,np.nan);s[:,:4]=a[:,:4]
        with self.assertRaisesRegex(ValueError,'упорядочена'):transition_stack([a,a-1],[s,s-1])
        with self.assertRaisesRegex(ValueError,'Шаги'):transition_stack([a,a+1],[s,s+1],(0,1))

    def test_fast_repair_exports_portable_maps_without_reusing_cv_accuracy(self):
        import json,tempfile
        from pathlib import Path
        from geosurface_plugin.grid_data import GridHeader,write_grd,read_grd
        from geosurface_plugin.boundary_rebuild import rebuild_boundary
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inp=root/'input';inp.mkdir()
            y,x=np.indices((42,60));known=x<22
            h=GridHeader(60,42,0,5900,0,4100)
            fields=[(100+2*x+.3*y+i*30).astype('f') for i in range(2)]
            rows=[]
            for i,z in enumerate(fields):
                write_grd(inp/f'source_{i}.grd',h,np.where(known,z,np.nan))
                write_grd(inp/f'map_{i}.grd',h,np.where(known,z,z+80))
                rows.append(dict(surface_id=str(i),title=f'H{i}',source=f'source_{i}.grd',completed_map=f'map_{i}.grd',
                    validation={'p80':123},known_cells=int(known.sum()),predicted_cells=int((~known).sum())))
            # No upper/lower indices and no joint_stack_model: legacy report.
            report=dict(target_grid=h.to_dict(),surfaces=rows,stratigraphy={'relations':[]})
            (inp/'quality_report.json').write_text(json.dumps(report))
            out=root/'new';r=rebuild_boundary(inp,out,lambda _:None)
            self.assertTrue(r['spatial_acceptance']['ready_for_stage_2'])
            self.assertFalse(r['joint_stack_model']['metrics_are_measured'])
            self.assertEqual(r['stratigraphy']['relations'][0]['upper_index'],0)
            for row,z in zip(r['surfaces'],fields):
                self.assertNotIn('validation',row)
                self.assertEqual(row['input_forecast_validation']['p80'],123)
                _,v=read_grd(out/row['completed_map']);np.testing.assert_array_equal(v[known],z[known])


if __name__=='__main__':unittest.main()
