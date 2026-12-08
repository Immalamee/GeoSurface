import unittest
import numpy as np
from geosurface_plugin.continuous_routing import distance_weights,distance_levels,sector_weights
class RoutingTests(unittest.TestCase):
 def test_sector_convention_matches_training_labels(self):
  k=np.zeros((151,151),bool);k[65:86,65:86]=True;w=sector_weights(k)
  for y,x,j in [(75,150,0),(150,75,1),(75,0,2),(0,75,3)]:self.assertEqual(int(w[:,y,x].argmax()),j)
 def test_positive_partition_with_overlapping_transitions(self):
  for a,b in [(1,2),(20,50),(50,51)]:
   d=np.linspace(0,100,1001);w=distance_weights(d,a,b);np.testing.assert_allclose(sum(w.values()),1,atol=2e-7)
   self.assertTrue(all(np.min(v)>=0 for v in w.values()))
 def test_distance_weight_has_no_step_at_old_thresholds(self):
  d=np.linspace(0,100,10001);w=distance_levels(d,40,80,(.62,.46,.30));self.assertLess(np.abs(np.diff(w)).max(),.001)
 def test_sector_partition_is_positive_and_has_no_hard_border(self):
  k=np.zeros((151,151),bool);k[50:100,50:100]=True;w=sector_weights(k);np.testing.assert_allclose(w.sum(axis=0),1,atol=2e-7);self.assertGreater(float(w.min()),0);self.assertLess(float(np.abs(np.diff(w,axis=1)).max()),.06)
 def test_texture_is_not_blurred_by_coefficient_blending(self):
  x=np.linspace(0,100,10001);detail=np.sin(3*x);a=detail+2;b=detail-5;c=detail+10;w=distance_weights(x,40,80)
  result=w['near']*a+w['middle']*b+w['far']*c;trend=2*w['near']-5*w['middle']+10*w['far'];np.testing.assert_allclose(result-trend,detail,atol=2e-6)
 def test_native_routing_does_not_reuse_cv_pixel_distances(self):
  from types import SimpleNamespace
  from geosurface_plugin.reconstruction_engine import _blend_full_candidates
  k=np.zeros((91,141),bool);k[:, :30]=True;c={'harmonic':np.zeros(k.shape,'f'),'a':np.ones(k.shape,'f')*10,'b':np.ones(k.shape,'f')*20}
  plan=SimpleNamespace(default_candidates=['harmonic'],default_weights=[1.],distance_plans={'near':{'candidates':['a'],'weights':[1.]},'middle':{'candidates':['b'],'weights':[1.]}},sector_plans={},selected_candidates=['a','b'],estimated_metrics=SimpleNamespace(p80=1.,p95=2.))
  a,_=_blend_full_candidates(c,plan,k,{'distance_quantiles':[10,20,30]});b,_=_blend_full_candidates(c,plan,k,{'distance_quantiles':[100,200,300]})
  np.testing.assert_array_equal(a,b)
 def test_sector_blending_is_a_convex_order_independent_partition(self):
  from types import SimpleNamespace
  from geosurface_plugin.reconstruction_engine import _blend_full_candidates
  k=np.zeros((91,141),bool);k[30:60,50:90]=True;c={'harmonic':np.ones(k.shape,'f')*7,'a':np.ones(k.shape,'f')*10,'b':np.ones(k.shape,'f')*20}
  rows={'0':{'candidates':['a'],'weights':[1.],'strength':.8},'1':{'candidates':['b'],'weights':[1.],'strength':.7}}
  p=SimpleNamespace(default_candidates=['harmonic'],default_weights=[1.],distance_plans={},sector_plans=rows,selected_candidates=['a','b'],estimated_metrics=SimpleNamespace(p80=1.,p95=2.))
  a,_=_blend_full_candidates(c,p,k,{});p.sector_plans=dict(reversed(list(rows.items())));b,_=_blend_full_candidates(c,p,k,{})
  np.testing.assert_allclose(a,b,atol=2e-6);self.assertTrue((a>=7-1e-6).all());self.assertTrue((a<=20+1e-6).all())
 def test_quadrant_convention_matches_coregional_training_labels(self):
  k=np.zeros((151,151),bool);k[65:86,65:86]=True;w=sector_weights(k,convention='quadrant')
  for y,x,j in [(130,130,0),(130,20,1),(20,20,2),(20,130,3)]:self.assertEqual(int(w[:,y,x].argmax()),j)
