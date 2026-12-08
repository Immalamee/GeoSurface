import unittest
from types import SimpleNamespace
import numpy as np
from geosurface_plugin.grid_data import GridHeader
from geosurface_plugin.native_bounded_stack import rebuild_native_stack

class NativeBoundedStackTests(unittest.TestCase):
 def test_two_five_eight_layers_native_shapes_and_immutable_values(self):
  yy,xx=np.mgrid[:18,:23];h=GridHeader(23,18,0,220,0,340);known=xx<12
  for n in [2,5,8]:
   source=[(xx*3+yy*2+100*i).astype('f') for i in range(n)]
   surfaces=[SimpleNamespace(header=h,known_mask=known,known_values=np.where(known,z,np.nan).astype('f')) for z in source]
   pairs=[SimpleNamespace(upper_index=i,lower_index=i+1,floor=2.,ceiling=250.,active=True) for i in range(n-1)]
   z,r=rebuild_native_stack(surfaces,pairs,[xx.astype('f'),yy.astype('f')],lambda t:None)
   self.assertEqual(z.shape,(n,18,23));self.assertFalse(r['prediction_accuracy_independent_validation'])
   for i in range(n):np.testing.assert_array_equal(z[i,known],source[i][known])
   self.assertTrue(np.isfinite(z).all());self.assertTrue(all(x['converged'] for x in r['linear_systems']))
 def test_grid_mismatch_rejected(self):
  h=GridHeader(10,9,0,9,0,8);s=[SimpleNamespace(header=h),SimpleNamespace(header=h)]
  p=[SimpleNamespace(active=True)]
  with self.assertRaises(ValueError):rebuild_native_stack(s,p,[np.zeros((2,3))],lambda x:None)
 def test_missing_relations_rejected(self):
  with self.assertRaises(ValueError):rebuild_native_stack([None,None],[],[],lambda x:None)
if __name__=='__main__':unittest.main()
