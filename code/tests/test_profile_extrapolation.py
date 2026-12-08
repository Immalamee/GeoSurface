import csv,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial import Delaunay,cKDTree
from geosurface_plugin.interprofile import ProfileSettings,run_interprofile
from geosurface_plugin.profile_extrapolation import target_grid,continue_group,directional_split,validate_extrapolation,interface_diagnostics
from geosurface_plugin.grid_data import read_grd

def example():
    x,y=np.meshgrid(np.linspace(0,2000,12),np.linspace(0,1800,11));xy=np.column_stack((x.ravel(),y.ravel()));z=100+.2*xy[:,0]-.1*xy[:,1]
    return xy,z

class ExtrapolationTests(unittest.TestCase):
    def settings(self,**kw):
        d=dict(operation='extrapolation',cell_size=100,extrapolation_distance=500,validation_buffer=50,validation_samples=100,validation_max_cells=10000,plate_max_cells=100000,forecast_validation_directions=4)
        d.update(kw);return ProfileSettings(**d)
    def test_plane_is_extended_outside_hull_not_nearest_filled(self):
        xy,z=example();cfg=self.settings();h=target_grid([SimpleNamespace(xy=xy)],cfg)
        maps,region,dist,r=continue_group(xy,z,h,cfg)
        xx,yy=np.meshgrid(h.x_coords(),h.y_coords());truth=100+.2*xx-.1*yy;external=region==2
        self.assertGreater(external.sum(),0);np.testing.assert_allclose(maps[0,region>0],truth[region>0],atol=1e-3)
        self.assertTrue(np.isnan(maps[0,region==0]).all());self.assertTrue(np.all(dist[external]<=500));self.assertTrue(r['interior_exact'])
        tri=Delaunay(xy);self.assertTrue(np.all(tri.find_simplex(np.column_stack((xx[external],yy[external])))<0))
        nearest=z[cKDTree(xy).query(np.column_stack((xx[external],yy[external])))[1]]
        self.assertGreater(float(np.max(abs(maps[0,external]-nearest))),1.)
    def test_multi_horizon_shared_geometry_and_affine_shift(self):
        xy,z=example();cfg=self.settings();h=target_grid([SimpleNamespace(xy=xy)],cfg)
        state=np.random.get_state();a,zone,d,r=continue_group(xy,np.column_stack([z,z+200,z+250]),h,cfg)
        state2=np.random.get_state();np.testing.assert_array_equal(state[1],state2[1])
        good=zone>0;np.testing.assert_allclose(a[1,good]-a[0,good],200,atol=1e-3);np.testing.assert_allclose(a[2,good]-a[1,good],50,atol=1e-3)
        self.assertTrue(all(x['converged'] for x in r['solver']))
    def test_positive_gaps_remain_nonnegative_on_external_nonlinear_field(self):
        xy,z=example();g=1+20*(1+np.sin(xy[:,0]/200))**2;cfg=self.settings();h=target_grid([SimpleNamespace(xy=xy)],cfg)
        a,zone,d,r=continue_group(xy,np.column_stack([z,z+g,z+g+10]),h,cfg)
        self.assertTrue(np.all(np.diff(a[:,zone>0],axis=0)>=0));self.assertTrue(r['coupled_gap_continuation'])
        with self.assertRaises(ValueError):continue_group(xy,np.column_stack([z,z-5]),h,cfg)
    def test_withheld_values_are_never_training_and_scores_really_external(self):
        xy,z=example();cfg=self.settings(validation_buffer=0);h=target_grid([SimpleNamespace(xy=xy)],cfg)
        calls=[]
        def fitted(train_xy,train_z,h,cfg,log,cancel):
            calls.append((train_xy.copy(),train_z.copy()))
            return continue_group(train_xy,train_z,h,cfg,log,cancel)
        with patch('geosurface_plugin.profile_extrapolation.continue_group',side_effect=fitted):r=validate_extrapolation(xy,z[:,None],h,cfg)
        self.assertEqual(len(calls),4);self.assertTrue(r['all_scores_external_to_training_hull']);self.assertGreater(r['metrics'][0]['evaluated'],0)
        for i,(tx,tz) in enumerate(calls):
            train,held,_=directional_split(xy,i,cfg);np.testing.assert_array_equal(tx,xy[train]);np.testing.assert_array_equal(tz[:,0],z[train]);self.assertFalse(np.any(train&held))
            self.assertTrue(np.all(Delaunay(tx).find_simplex(xy[held])<0))
        self.assertLess(r['metrics'][0]['mae'],1e-3)
    def test_no_extrapolation_domain_cannot_be_called_extrapolation(self):
        xy,z=example();cfg=self.settings(target_bounds=[0,2000,0,1800]);h=target_grid([SimpleNamespace(xy=xy)],cfg)
        a,zone,d,r=continue_group(xy,z,h,cfg);self.assertFalse((zone==2).any())
    def test_limits_and_excluded_source_points_are_explicit_errors(self):
        xy,z=example()
        for cfg in [self.settings(plate_max_cells=100),self.settings(target_bounds=[100,2000,0,1800])]:
            with self.assertRaises(ValueError):target_grid([SimpleNamespace(xy=xy)],cfg)
    def test_cancel_not_silently_a_success(self):
        xy,z=example();cfg=self.settings();h=target_grid([SimpleNamespace(xy=xy)],cfg)
        with self.assertRaises(InterruptedError):continue_group(xy,z,h,cfg,cancel=lambda:True)
    def test_full_pipeline_exports_forecast_zones_and_raw_points(self):
        xy,z=example();cfg=self.settings(assume_metric=True)
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'a.csv'
            with src.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['X','Y','VALUE']);w.writerows([*p,v] for p,v in zip(xy,z))
            out=Path(td)/'out';r=run_interprofile(src,out,cfg,log=lambda _:None)
            self.assertTrue(r['extrapolation_enabled']);self.assertGreater(r['layers'][0]['external_cells'],0)
            h,zone=read_grd(out/'zones/a_zone.grd');self.assertTrue((zone==2).any())
            raw=np.load(out/'source_points/a.npz');np.testing.assert_array_equal(raw['xy'],xy);np.testing.assert_array_equal(raw['z'],z)
            self.assertTrue((out/'index.html').is_file());json.loads((out/'quality_report.json').read_text())
            self.assertTrue(r['layers'][0]['interface']['passed'])
    def test_different_point_geometries_share_one_project_and_verify_stack(self):
        xy,z=example();cfg=self.settings(assume_metric=True,order_confirmed=True,forecast_validation_directions=2)
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'input';src.mkdir()
            for name,p,v in [('2_deep',xy,z),('1_shallow',xy+25,z+500)]:
                with (src/(name+'.csv')).open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(['X','Y','VALUE']);w.writerows([*a,b] for a,b in zip(p,v))
            r=run_interprofile(src,Path(td)/'out',cfg,log=lambda _:None)
            self.assertEqual(len(r['layers']),2);self.assertEqual(r['final_physical'][0]['crossings'],0)
            self.assertTrue(all(a['external_cells']>0 for a in r['layers']))
