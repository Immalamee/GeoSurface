import unittest
import numpy as np
from scipy.ndimage import gaussian_filter
from geosurface_plugin.texture_guard import texture_retention

class TextureGuardTests(unittest.TestCase):
 def field(self):
  y,x=np.indices((120,180));return (50+.2*x+.1*y+4*np.sin(.5*x)*np.cos(.35*y)).astype('f')
 def test_flattened_forecast_is_rejected(self):
  z=self.field();r=texture_retention(z,gaussian_filter(z,8.),np.ones(z.shape,bool));self.assertFalse(r['passed'])
 def test_smooth_offset_preserves_fine_structure(self):
  z=self.field();y,x=np.indices(z.shape);r=texture_retention(z,z+.002*x+.001*y,np.ones(z.shape,bool));self.assertTrue(r['passed'])
 def test_exact_noop_including_flat_surface(self):
  for z in [self.field(),np.ones((60,70),dtype='f')]:self.assertTrue(texture_retention(z,z,np.ones(z.shape,bool))['passed'])
 def test_exclusion_is_only_a_local_preexisting_defect(self):
  z=self.field();defect=np.zeros(z.shape,bool);defect[50:52,60:62]=True
  self.assertFalse(texture_retention(z,gaussian_filter(z,8),np.ones(z.shape,bool),defect)['passed'])
