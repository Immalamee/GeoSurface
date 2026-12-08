import unittest
from pathlib import Path
import tempfile
import numpy as np

from geosurface_plugin.coherent_stack import (
    JointSettings, anchor_stack, fit_predict, harmonic_residual, load_feature_cache,
)
from geosurface_plugin.grid_data import GridHeader,write_grd
from geosurface_plugin.surface_alignment import AlignmentSurface,AlignmentSettings,PairModel,_align_arrays


class JointStackTests(unittest.TestCase):
    def test_common_diffusion_preserves_measured_gap_order(self):
        y,x=np.mgrid[:36,:44];known=x<12
        obs=np.stack([.02*x+.01*y,10+.05*x+.01*y,30+.08*x+.01*y],axis=-1).astype('f')
        pred=np.stack([np.sin(x/8),15+2*np.sin(x/8),35+3*np.sin(x/8)],axis=-1).astype('f')
        for screening in (0.,.003,.3):
            z=harmonic_residual(obs,pred,known,screening=screening)
            np.testing.assert_array_equal(z[known],obs[known])
            self.assertTrue(np.all(np.diff(z,axis=-1)>0))

    def test_heldout_source_values_do_not_leak_into_forecast(self):
        y,x=np.mgrid[:30,:35];known=x<18
        source=[(x+y*.2).astype('f'),(20+x+y*.3).astype('f')]
        features=np.stack([np.sin(x/8)+y/30,np.cos(y/9)+x/40]).astype('f')
        settings=JointSettings(trees=6,max_training_rows=2000,jobs=1)
        a=fit_predict(source,features,known,settings,(.03,))[.03]
        changed=[s.copy() for s in source]
        for s in changed:s[~known]+=10000
        b=fit_predict(changed,features,known,settings,(.03,))[.03]
        for v,w in zip(a,b):np.testing.assert_array_equal(v,w)

    def test_partial_fixed_anchors_remain_exact_and_forecast_ordered(self):
        values=[np.full((12,12),10*i,np.float32) for i in range(4)]
        sources=[np.full((12,12),np.nan,np.float32) for _ in values]
        sources[0][:4]=3;sources[3][:4]=45
        sources[1][4:8]=19
        out=anchor_stack(values,sources)
        for z,s in zip(out,sources):np.testing.assert_array_equal(z[np.isfinite(s)],s[np.isfinite(s)])
        self.assertTrue(np.all(np.diff(np.stack(out),axis=0)>0))

    def test_changed_transform_invalidates_feature_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'f.grd';h=GridHeader(12,12,0,11,0,11)
            write_grd(path,h,np.ones(h.shape,np.float32))
            _,_,first=load_feature_cache([path],h,root/'cache',lambda m:None)
            _,_,second=load_feature_cache([path],h,root/'cache',lambda m:None)
            self.assertFalse(first['hit']);self.assertTrue(second['hit'])
            write_grd(path,h,np.full(h.shape,2,np.float32))
            value,_,third=load_feature_cache([path],h,root/'cache',lambda m:None)
            self.assertFalse(third['hit']);self.assertNotEqual(first['key'],third['key'])
            self.assertTrue(np.all(value==2))

    def test_consistent_stack_is_not_reinterpreted_as_rejected_alignment(self):
        h=GridHeader(40,40,0,39,0,39);known=np.indices(h.shape)[1]<20
        values=[np.full(h.shape,20*i,np.float32) for i in range(2)]
        surfaces=[AlignmentSurface(str(i),str(i),h,Path('unused'),None,None,
                    z,None,z.copy(),known,np.ones_like(z),40.,20*i) for i,z in enumerate(values)]
        pair=PairModel(0,1,'0','1','0','1',True,'test',1.,800,.3,10.,20.,30.,35.,0)
        result,diag,_=_align_arrays(surfaces,[pair],AlignmentSettings(),log=lambda m:None)
        self.assertTrue(diag['no_alignment_required'])
        self.assertEqual(diag['closure_gate']['status'],'READY_FOR_STAGE_3')
        for a,b in zip(result,values):np.testing.assert_array_equal(a,b)


if __name__=='__main__':unittest.main()
