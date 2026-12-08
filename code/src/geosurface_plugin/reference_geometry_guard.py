"""Compare ALL delivered geometry with the immutable incoming reference.

Protect isotropic/cellular texture as well as directional stripes. This guard
must receive the original Stage1 map, never a newly rebuilt intermediate.
"""
import numpy as np
from scipy.ndimage import gaussian_filter,uniform_filter,binary_erosion,binary_dilation


def reference_geometry_retention(before,after,mutable,defects=None):
 before=np.asarray(before,dtype=np.float32);after=np.asarray(after,dtype=np.float32);mutable=np.asarray(mutable,bool)
 if before.shape!=after.shape or mutable.shape!=before.shape:raise ValueError('Reference geometry grid mismatch')
 if not np.isfinite(before).all() or not np.isfinite(after).all():return dict(passed=False,reason='nonfinite output')
 scale=max(float(np.percentile(before,95)-np.percentile(before,5)),1e-6)
 numerical=max(float(np.max(abs(before)))*np.finfo('f').eps*32,scale*.001,1e-8)
 delta=after-before;rows=[]
 for sigma in (2.,5.,15.):
  halo=int(np.ceil(4*sigma))+4;support=binary_erosion(mutable,iterations=halo,border_value=0)
  if defects is not None:support&=~binary_dilation(np.asarray(defects,bool),iterations=halo)
  detail=before-gaussian_filter(before,sigma,mode='reflect')
  change=delta-gaussian_filter(delta,sigma,mode='reflect')
  baseline=np.sqrt(np.maximum(uniform_filter(detail*detail,9,mode='reflect'),0))
  correction=np.sqrt(np.maximum(uniform_filter(change*change,9,mode='reflect'),0))
  replacement=support&(correction>.25*np.maximum(baseline,numerical))
  fraction=float(replacement.sum()/max(int(support.sum()),1))
  rows.append(dict(scale_cells=sigma,evaluated_cells=int(support.sum()),replaced_geometry_fraction=fraction,passed=fraction<=.01))
 return dict(passed=all(r['passed'] for r in rows),scales=rows,maximum_changed_detail_ratio=.25,maximum_replaced_fraction=.01,scope='immutable_input_reference_after_all_operations',signal_floor_m=numerical)
