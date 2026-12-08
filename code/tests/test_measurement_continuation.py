import unittest
import numpy as np
from geosurface_plugin.measurement_continuation import slope_anchors, continue_measurements

class MeasurementContinuationTests(unittest.TestCase):
    def test_plane_arbitrary_spacing_and_both_directions(self):
        yy,xx=np.mgrid[:17,:23]; plane=3*xx+7*yy+50.
        for missing in [xx>11,xx<11,yy>8,yy<8]:
            source=np.where(missing,np.nan,plane)
            a,k,v=slope_anchors(source,dx=2,dy=9)
            np.testing.assert_allclose(a[v],plane[v])
            z,r=continue_measurements(plane+250,source,dx=2,dy=9)
            np.testing.assert_allclose(z,plane,atol=2e-4)
            self.assertTrue(r['converged'])
    def test_measured_values_exact_and_forecast_detail_retained(self):
        yy,xx=np.mgrid[:25,:31]; detail=np.where(xx>18,np.sin((xx-18)*.7)*np.cos(yy*.4),0.)
        p=(xx+yy+detail).astype('f');s=p.copy();s[:,18:]=np.nan
        z,r=continue_measurements(p,s)
        np.testing.assert_array_equal(z,np.where(np.isfinite(s),s,p))
    def test_no_wrapping_and_no_single_point_slope(self):
        s=np.full((9,13),np.nan);s[0,0]=3.;s[-1,-1]=2.
        a,k,v=slope_anchors(s)
        self.assertFalse(v.any());self.assertEqual(k.sum(),2)
    def test_two_five_eight_layer_packs(self):
        yy,xx=np.mgrid[:14,:19]
        for count in [2,5,8]:
            for i in range(count):
                plane=(5*xx+2*yy+100*i).astype('f');s=np.where(xx<9,plane,np.nan)
                z,r=continue_measurements(plane-1000,s)
                np.testing.assert_allclose(z,plane,atol=5e-4)

if __name__=='__main__':unittest.main()
