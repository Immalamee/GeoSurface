import csv,json,struct,tempfile,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from geosurface_plugin.profile_data import load_horizons,_shp_points,_dbf
from geosurface_plugin.interprofile import ProfileSettings,validation_split,run_interprofile,anchor_stencil,sample_grid,align_profiles
from geosurface_plugin.grid_data import GridHeader,read_grd

def write_csv(path,xy,z,ids=None):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['X','Y','VALUE']+(['PROFILE_ID'] if ids is not None else []))
        for i,(p,v) in enumerate(zip(xy,z)):w.writerow([*p,v]+([ids[i]] if ids is not None else []))

class PointInputTests(unittest.TestCase):
    def test_crs_required_and_duplicate_conflicts_not_averaged(self):
        with tempfile.TemporaryDirectory() as td:
            x,y=np.meshgrid(np.arange(5),np.arange(5));xy=np.column_stack((x.ravel(),y.ravel()));z=xy[:,0]+xy[:,1]
            p=Path(td)/'a.csv';write_csv(p,xy,z)
            with self.assertRaisesRegex(ValueError,'метрические'):load_horizons(p)
            self.assertEqual(len(load_horizons(p,assume_metric=True)[0].z),25)
            write_csv(p,np.vstack((xy,xy[0])),np.r_[z,100])
            with self.assertRaisesRegex(ValueError,'Противоречащие'):load_horizons(p,assume_metric=True)
    def test_csv_nonfinite_rejected_and_equal_duplicates_collapsed(self):
        with tempfile.TemporaryDirectory() as td:
            x,y=np.meshgrid(np.arange(5),np.arange(5));xy=np.column_stack((x.ravel(),y.ravel()));z=xy.sum(axis=1)
            p=Path(td)/'a.csv';write_csv(p,np.vstack((xy,xy[0],[np.nan,0])),np.r_[z,z[0],2])
            h=load_horizons(p,assume_metric=True)[0];self.assertEqual(len(h.z),25);self.assertEqual(h.rejected_records,1)
    def test_malformed_shp_and_dbf(self):
        for data in [b'',b'abc',b'\0'*100]:
            with self.assertRaises(ValueError):_shp_points(data)
        with self.assertRaises(ValueError):_dbf(b'abc')
    def test_noncollinear_required(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'a.csv';write_csv(p,np.column_stack((np.arange(20),np.arange(20))),np.arange(20))
            with self.assertRaisesRegex(ValueError,'прямой'):load_horizons(p,assume_metric=True)

class ValidationTests(unittest.TestCase):
    def test_blocks_never_split_and_buffer_excludes_neighbours(self):
        x,y=np.meshgrid(np.arange(30),np.arange(30));xy=np.column_stack((x.ravel(),y.ravel()));cfg=ProfileSettings(validation_block=6,validation_buffer=2,folds=3)
        for fold in range(3):
            train,held,kind=validation_split(xy,fold,cfg)
            self.assertFalse(np.any(train&held));self.assertGreater(train.sum(),10)
            self.assertGreater(cKDTree(xy[held]).query(xy[train])[0].min(),2)
            ij=np.floor((xy-xy.min(axis=0))/6).astype(int)
            for block in np.unique(ij,axis=0):
                mask=(ij==block).all(axis=1);self.assertEqual(len(np.unique(held[mask])),1)
    def test_whole_profile_ids_are_withheld(self):
        xy=np.array([(x,y) for x in range(20) for y in range(20)],float);ids=np.array([str(int(x)//2) for x,y in xy]);cfg=ProfileSettings(validation_buffer=.1)
        for fold in range(3):
            train,held,_=validation_split(xy,fold,cfg,ids)
            self.assertFalse(set(ids[train])&set(ids[held]))

class RasterAndAlignmentTests(unittest.TestCase):
    def test_protected_stencil_preserves_offgrid_evaluation(self):
        h=GridHeader(101,91,0,100,0,90);yy,xx=np.indices(h.shape);xy=np.array([[10.2,20.7],[50.8,60.1]])
        z=(xx+.3*yy).astype('f');mask=anchor_stencil(h,xy);after=z.copy();after[~mask]+=500
        np.testing.assert_array_equal(sample_grid(h,z,xy),sample_grid(h,after,xy))
    def test_alignment_mask_and_fixed_conflict_not_silently_accepted(self):
        h=GridHeader(130,130,0,129,0,129);v=np.stack([np.zeros(h.shape),np.ones(h.shape)*20]).astype('f');v[:,0,:]=np.nan;v[1,60,60]=-10
        anchors=np.zeros(v.shape,bool);anchors[:,60,60]=True
        hh=[SimpleNamespace(name='a'),SimpleNamespace(name='b')];cfg=ProfileSettings(run_alignment=True,order_confirmed=True)
        a,r=align_profiles(v,anchors,hh,h,cfg)
        self.assertEqual(r['status'],'BLOCKED_STAGE2');self.assertTrue(r['stencil_values_preserved']);self.assertTrue(np.isnan(a[:,0,:]).all());np.testing.assert_array_equal(v[:,60,60],a[:,60,60])
    def test_alignment_exact_noop_and_bounds_validation(self):
        h=GridHeader(20,20,0,19,0,19);v=np.stack([np.zeros(h.shape),np.ones(h.shape)*20]).astype('f');anchors=np.zeros(v.shape,bool);hh=[SimpleNamespace(name='a'),SimpleNamespace(name='b')]
        a,r=align_profiles(v,anchors,hh,h,ProfileSettings(order_confirmed=True))
        np.testing.assert_array_equal(a,v);self.assertEqual(r['status'],'ALIGNED_PROFILE_STENCILS_PRESERVED')
        with self.assertRaises(ValueError):align_profiles(v,anchors,hh,h,ProfileSettings())

    def test_projection_repairs_free_violation_without_touching_other_columns(self):
        h=GridHeader(160,160,0,159,0,159);yy,xx=np.indices(h.shape);base=(.5*xx+.2*yy).astype('f');v=np.stack([base,base+30]);v[1,80,80]=v[0,80,80]-10
        mask=np.zeros(v.shape,bool);mask[:,20:25,20:25]=True;hh=[SimpleNamespace(name='a'),SimpleNamespace(name='b')]
        a,r=align_profiles(v,mask,hh,h,ProfileSettings(order_confirmed=True))
        self.assertEqual(r['intervals'][0]['crossings_after'],0)
        untouched=np.ones(h.shape,bool);untouched[80,80]=False
        np.testing.assert_array_equal(a[:,untouched],v[:,untouched]);np.testing.assert_array_equal(a[mask],v[mask])

class EndToEndTests(unittest.TestCase):
    def test_shared_and_different_geometries_export_and_no_external_fill(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'inputs';src.mkdir();x,y=np.meshgrid(np.arange(0,21,1.3),np.arange(0,21,2.1));xy=np.column_stack((x.ravel(),y.ravel()));z=xy[:,0]+2*xy[:,1]
            write_csv(src/'2_deep.csv',xy,z);write_csv(src/'1_shallow.csv',xy+.15,z+20)
            cfg=ProfileSettings(assume_metric=True,cell_size=1,support_distance=5,validation_block=5,validation_buffer=.2,folds=2,validation_samples=200,method='linear',run_alignment=True,order_confirmed=True)
            out=root/'output';r=run_interprofile(src,out,cfg,log=lambda _:None)
            self.assertTrue(r['source_points_unchanged']);self.assertTrue(r['export_grd_readback_exact']);self.assertEqual(len(r['layers']),2)
            for row in r['layers']:
                h,v=read_grd(out/'Stage1/maps'/(row['name']+'.grd'));self.assertTrue(np.isnan(v).any());self.assertTrue(np.isfinite(v).any());self.assertEqual(row['stage2_point_evaluation_change'],0.)
            self.assertTrue((out/'index.html').exists());json.loads((out/'quality_report.json').read_text())
            with self.assertRaises(ValueError):run_interprofile(src,out,cfg)
    def test_cancel_does_not_publish_a_success_report(self):
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'a.csv';xy=np.array([(x,y) for x in range(10) for y in range(10)],float);write_csv(src,xy,xy.sum(axis=1));out=Path(td)/'out'
            with self.assertRaises(InterruptedError):run_interprofile(src,out,ProfileSettings(assume_metric=True,cell_size=1,support_distance=5,validation_block=3),log=lambda _:None,cancel=lambda:True)
            self.assertFalse((out/'quality_report.json').exists())

if __name__=='__main__':unittest.main()
