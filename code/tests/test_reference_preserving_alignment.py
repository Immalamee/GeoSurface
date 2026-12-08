import unittest
from types import SimpleNamespace
import numpy as np
from geosurface_plugin.grid_data import GridHeader
from geosurface_plugin.reference_preserving_alignment import align_reference_stack
class ReferenceAlignmentTests(unittest.TestCase):
 def make(self,n):
  yy,xx=np.mgrid[:80,:110];k=xx<40;h=GridHeader(110,80,0,10900,0,7900);s=[]
  for i in range(n):
   z=(xx*.1+yy*.2+i*100).astype('f');observed=np.where(k,z,np.nan).astype('f')
   s.append(SimpleNamespace(values=z.copy(),known_values=observed,known_mask=k,title=str(i),header=h,robust_scale=100.))
  p=[SimpleNamespace(upper_index=i,lower_index=i+1,upper_title=str(i),lower_title=str(i+1),active=True,floor=5.,ceiling=250.,median=100.) for i in range(n-1)]
  return s,p
 def test_two_five_eight_packs_fix_only_bad_columns(self):
  for n in [2,5,8]:
   s,p=self.make(n);s[1].values[35,80]=s[0].values[35,80]-20;before=np.stack([a.values for a in s]);after,r=align_reference_stack(s,p,reviewed_reference=True)
   self.assertEqual(r['physical_after']['crossings'],0);self.assertEqual(r['physical_after']['floor_violations'],0);self.assertEqual(r['known_changed'],0)
   intact=np.ones(before.shape[1:],bool);intact[35,80]=False;np.testing.assert_array_equal(after[:,intact],before[:,intact])
   for i,a in enumerate(s):np.testing.assert_array_equal(after[i,a.known_mask],a.known_values[a.known_mask])
   self.assertEqual(r['reference_scope'],'actual_original_input_before_any_operation')
 def test_noop_is_exact(self):
  s,p=self.make(3);before=np.stack([a.values for a in s]);after,r=align_reference_stack(s,p,reviewed_reference=True);np.testing.assert_array_equal(before,after);self.assertEqual(r['changed_values'],0)
 def test_changed_measured_input_is_rejected(self):
  s,p=self.make(3);s[0].values[1,1]+=10
  with self.assertRaises(ValueError):align_reference_stack(s,p)
if __name__=='__main__':unittest.main()
