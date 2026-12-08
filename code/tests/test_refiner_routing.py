import unittest
import numpy as np
from scipy.ndimage import distance_transform_edt
from unittest.mock import patch
from geosurface_plugin.continuous_routing import mix_absolute_residuals,blend_sector_residuals,sampled_partition

class RefinerRoutingTests(unittest.TestCase):
 def test_no_change_weight_really_preserves_ninety_five_percent(self):
  champion=np.array([10.,20.],'f');base=np.array([0.,0.],'f')
  correction=mix_absolute_residuals({'expert':np.array([100.,200.],'f')},base,champion,{'expert':.05,'no_change':.95},1.)
  np.testing.assert_allclose(champion+correction,[14.5,29.],atol=1e-6)
 def test_no_change_is_exact_identity_even_if_model_differs(self):
  champion=np.arange(8,dtype='f');out=mix_absolute_residuals({'expert':champion+1000},champion+200,champion,{'no_change':1.},9.)
  np.testing.assert_array_equal(out,np.zeros_like(out))
 def test_sector_routing_keeps_shared_detail_without_old_threshold_steps(self):
  y,x=np.indices((151,151));k=(x<28)&(y>25)&(y<125);d=distance_transform_edt(~k);indices=np.flatnonzero(~k)
  base=(np.sin(x*.7)+np.cos(y*.51)).ravel()[indices].astype('f')
  candidates={'a':base+5,'b':base-8};plans={str(s):{z:{'a':.25,'b':.25,'no_change':.5} for z in ('near','middle','far')} for s in range(4)}
  out=blend_sector_residuals(candidates,base,k,d,plans,indices)
  np.testing.assert_allclose(out,-.75,atol=2e-6)
  partition=sampled_partition(d,k,indices,sectoral=True)
  np.testing.assert_allclose(partition.sum(axis=(1,2)),1,atol=3e-7)
 def test_held_out_scores_use_continuous_weights_not_zone_identity(self):
  from geosurface_plugin.integrated_finalizer import _fit_nested_stack
  n=900;truth=np.ones(n,'f');base=np.zeros(n,'f');fold=np.repeat(np.arange(3),n//3);zone=np.tile(np.repeat(np.arange(3),100),3)
  partition=np.broadcast_to([.2,.3,.5],(n,3)).copy()
  # Different training-zone weights expose a discontinuous evaluation path.
  def fit(_,target):
   group=fit.counter%3;fit.counter+=1
   return np.array([(.2,.4,.8)[group],1-(.2,.4,.8)[group]])
  fit.counter=0
  with patch('geosurface_plugin.integrated_finalizer._fit_simplex',side_effect=fit):
   _,_,oof,_=_fit_nested_stack(truth,base,fold,zone,{'expert':np.ones(n)},1.,zone_partition=partition)
  np.testing.assert_allclose(oof,.56,atol=1e-7)

if __name__=='__main__':unittest.main()
