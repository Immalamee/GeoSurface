import unittest
import numpy as np
from test_final_alignment import stack
from geosurface_plugin.boundary_correction import repair_stack
from geosurface_plugin.seam_guard import stack_metrics

class BoundaryCorrectionTests(unittest.TestCase):
    def test_existing_seam_is_rejected_even_with_valid_thickness(self):
        r,p=stack(3)
        for s in r:s.values[~s.known_mask]+=40
        self.assertFalse(stack_metrics([s.values for s in r],r,p)['passed'])

    def test_plane_offset_matches_slope_without_blurring_original_detail(self):
        r,p=stack(3,shape=(45,75))
        for s in r:s.values[~s.known_mask]+=40
        z,d=repair_stack(r,p,iterations=160,log=lambda _:None)
        self.assertTrue(stack_metrics(z,r,p)['passed'])
        for a,s in zip(z,r):np.testing.assert_array_equal(a[s.known_mask],s.known_values[s.known_mask])
        self.assertEqual(d['metrics']['crossings'],0)

    def test_valid_surface_with_real_structural_break_is_an_exact_noop(self):
        r,p=stack(3);y,x=np.indices(r[0].values.shape)
        for s in r:
            s.values+=np.where(y>32,80,0).astype('f');s.known_values[s.known_mask]=s.values[s.known_mask]
        out,d=repair_stack(r,p,log=lambda _:None)
        self.assertEqual(d['iterations'],0)
        for a,s in zip(out,r):np.testing.assert_array_equal(a,s.values)

    def test_different_spacing_layer_counts_and_masks(self):
        for n,shape,cell,foot in [(2,(34,52),(100,250),'west'),(5,(45,65),(500,100),'island'),(8,(30,48),(200,200),'west')]:
            r,p=stack(n,shape,cell,footprint=foot)
            for i,s in enumerate(r):s.values[~s.known_mask]+=(-1)**i*15
            out,d=repair_stack(r,p,iterations=100,log=lambda _:None)
            self.assertEqual(d['metrics']['crossings'],0)
            self.assertEqual(d['metrics']['floor_violations'],0)
            self.assertEqual(d['metrics']['extreme_thickness'],0)
            for a,s in zip(out,r):
                np.testing.assert_array_equal(a[s.known_mask],s.known_values[s.known_mask])
                self.assertGreaterEqual(float(a.min()),float(s.values.min()))
                self.assertLessEqual(float(a.max()),float(s.values.max()))

    def test_measured_anchor_mutation_is_rejected(self):
        r,p=stack(2);r[0].values[3,3]+=1
        with self.assertRaisesRegex(ValueError,'изменил измерения'):repair_stack(r,p,log=lambda _:None)

if __name__=='__main__':unittest.main()
