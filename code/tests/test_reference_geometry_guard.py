import unittest
import numpy as np
from geosurface_plugin.reference_geometry_guard import reference_geometry_retention
class ReferenceGeometryTests(unittest.TestCase):
 def setUp(self):
  self.y,self.x=np.mgrid[:200,:240];self.before=(self.x*.1+self.y*.2+100).astype('f');self.mask=self.x>50
 def test_identity_retains_geometry(self):
  self.assertTrue(reference_geometry_retention(self.before,self.before,self.mask)['passed'])
 def test_affine_correction_is_not_new_texture(self):
  after=self.before+(self.x*.03+self.y*.01).astype('f')
  self.assertTrue(reference_geometry_retention(self.before,after,self.mask)['passed'])
 def test_cellular_and_circular_texture_is_rejected(self):
  cellular=(8*np.sin(self.x*.25)*np.sin(self.y*.21)).astype('f')
  rings=(8*np.sin(np.hypot(self.x-140,self.y-80)*.3)).astype('f')
  for noise in [cellular,rings]:self.assertFalse(reference_geometry_retention(self.before,self.before+noise,self.mask)['passed'])
 def test_missing_values_do_not_pass(self):
  after=self.before.copy();after[70,160]=np.nan
  self.assertFalse(reference_geometry_retention(self.before,after,self.mask)['passed'])
if __name__=='__main__':unittest.main()
