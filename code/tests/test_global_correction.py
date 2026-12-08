import unittest
import numpy as np
from test_final_alignment import stack
from geosurface_plugin.global_correction import repair_global_candidate
from geosurface_plugin.seam_guard import stack_metrics
from geosurface_plugin.elliptic_extension import EllipticExtension
class GlobalCorrectionTests(unittest.TestCase):
 def test_true_plane_continues_outward_beyond_measured_range(self):
  for n in (2,5,8):
   s,p=stack(n,shape=(65,85),cell=(100,250))
   for a in s:a.values[~a.known_mask]+=20
   out,d=repair_global_candidate(s,p,log=lambda _:None)
   self.assertTrue(d['linear_solver_verified']);self.assertTrue(stack_metrics(out,s,p)['passed'])
   for z,a in zip(out,s):np.testing.assert_array_equal(z[a.known_mask],a.known_values[a.known_mask])
 def test_clean_input_is_exact_noop(self):
  s,p=stack(3);out,d=repair_global_candidate(s,p,log=lambda _:None)
  self.assertFalse(d['applied'])
  for z,a in zip(out,s):np.testing.assert_array_equal(z,a.values)
 def test_shared_positive_screened_operator_preserves_stack_order(self):
  y,x=np.indices((37,53));known=x<12;system=EllipticExtension(known,100,230,screening=.02)
  z=10+x*.1+y*.05;gap=2.+.04*x;prior=np.sin(x*.06)+50
  a,d=system.solve(z,prior);b,e=system.solve(z+gap,prior+3)
  self.assertTrue(d['converged'] and e['converged']);self.assertTrue(((b-a)>0).all())
 def test_missing_source_cannot_be_treated_as_success(self):
  s,p=stack(2);s[0].known_values=None
  with self.assertRaises(ValueError):repair_global_candidate(s,p,log=lambda _:None)
