"""Closest vertical correction of a frozen native Stage1 reference.

Stage2 acceptance is distinct from the absolute Stage1 interface diagnostic.
A reviewed reference authorizes ray non-regression, not a false full READY.
"""
import numpy as np
from .local_stack_alignment import project,assess,interval_metrics,totals
from .stage1_ray_guard import assess_stage1_rays
from .seam_guard import stack_metrics
from .reference_geometry_guard import reference_geometry_retention
from .surface_alignment import AlignmentSettings


def align_reference_stack(surfaces,pairs,reviewed_reference=False,log=lambda t:None):
 if len(surfaces)<2 or len(pairs)!=len(surfaces)-1:raise ValueError('Ordered surfaces and adjacent relations are required')
 original=np.stack([a.values for a in surfaces]).astype('f')
 for a in surfaces:
  if a.known_values is None or not a.known_mask.any():raise ValueError('Original measured source GRD is required for every horizon')
  if not np.array_equal(a.values[a.known_mask],a.known_values[a.known_mask]):raise ValueError('Input Stage1 changed original measured values: '+a.title)
 if not np.isfinite(original).all():raise ValueError('Input Stage1 contains missing cells')
 mobility=np.stack([~a.known_mask for a in surfaces]).astype('f')
 log('Project only violating vertical columns')
 final,iterations=project(original,mobility,pairs,[(p.floor,p.ceiling) for p in pairs],300);final=final.astype('f')
 relations=[dict(active=p.active,upper_index=p.upper_index,lower_index=p.lower_index,upper=p.upper_title,lower=p.lower_title) for p in pairs]
 h=surfaces[0].header
 baseline=assess_stage1_rays(original,[a.known_mask for a in surfaces],relations,(h.dx,h.dy)) if reviewed_reference else None
 log('Check all delivered surfaces and thickness maps against the frozen reference')
 metrics,strict_checks,spatial,plateaus,rays=assess(original,final,surfaces,pairs,AlignmentSettings(reference_reviewed=reviewed_reference),baseline)
 seam_before=stack_metrics(original,surfaces,pairs);seam_after=stack_metrics(final,surfaces,pairs)
 seam_rows=[]
 for b,a in zip(seam_before['maps'],seam_after['maps']):
  if not b.get('evaluated'):ok=bool(b.get('passed') and a.get('passed'))
  else:
   ok=bool(a.get('evaluated') and a['jump_p95']<=b['jump_p95']*1.005+1e-6 and a['curvature_p95']<=b['curvature_p95']*1.005+1e-8)
  seam_rows.append(dict(map=b['map'],passed=ok))
 defects=np.zeros(original.shape[1:],bool)
 for p in pairs:
  if p.active:
   gap=original[p.lower_index]-original[p.upper_index]
   defects|=((gap<p.floor)|(gap>p.ceiling))&~(surfaces[p.upper_index].known_mask&surfaces[p.lower_index].known_mask)
 geometry=[]
 for i,a in enumerate(surfaces):geometry.append(dict(map=a.title,kind='surface',**reference_geometry_retention(original[i],final[i],~a.known_mask,defects)))
 for p in pairs:
  if p.active:
   u,l=p.upper_index,p.lower_index;geometry.append(dict(map=p.upper_title+' → '+p.lower_title,kind='thickness',**reference_geometry_retention(original[l]-original[u],final[l]-final[u],~(surfaces[l].known_mask&surfaces[u].known_mask),defects)))
 # Retain every absolute diagnostic in the report. Relative Stage2 acceptance
 # cannot change a failed source interface into a full-pipeline READY.
 stage2_checks={k:v for k,v in strict_checks.items() if k!='measurement_forecast_interface_passed'}
 stage2_checks['reference_geometry_preserved_after_all_operations']=all(x['passed'] for x in geometry)
 stage2_checks['existing_interfaces_not_worsened']=all(x['passed'] for x in seam_rows)
 accepted=all(stage2_checks.values());full_ready=accepted and all(strict_checks.values())
 changed=int(np.count_nonzero(final!=original))
 report=dict(engine_build='stage2-reference-preserving-v22',stage2_status='ALIGNED_REFERENCE_PRESERVED' if accepted else 'BLOCKED_STAGE2',closure_gate='READY_FOR_STAGE_3' if full_ready else ('BLOCKED_STAGE1_INTERFACE' if accepted else 'BLOCKED_STAGE2'),physical_before=totals(interval_metrics(original,surfaces,pairs)),physical_after=metrics,strict_checks=strict_checks,stage2_checks=stage2_checks,spatial_guard=spatial,plateaus=plateaus,rays=rays,reference_geometry=geometry,interface_before=seam_before,interface_after=seam_after,interface_nonregression=seam_rows,changed_values=changed,total_values=int(original.size),unchanged_fraction=1-changed/original.size,changed_by_layer=[dict(surface=a.title,changed_values=int(np.count_nonzero(final[i]!=original[i])),max_correction_m=float(np.max(abs(final[i]-original[i])))) for i,a in enumerate(surfaces)],known_changed=sum(int(np.count_nonzero(final[i][a.known_mask]!=a.known_values[a.known_mask])) for i,a in enumerate(surfaces)),prediction_retrained=False,reviewed_reference=bool(reviewed_reference),projection_iterations=iterations,reference_scope='actual_original_input_before_any_operation',prediction_accuracy_independent_validation=False)
 return final,report
