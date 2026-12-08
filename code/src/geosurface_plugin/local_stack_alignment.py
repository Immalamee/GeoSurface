"""Local constrained correction, independent of dataset names and layer count.

Minimise weighted displacement plus edge-aware XY roughness of displacement.
Vertical projections use Dykstra's algorithm; fixed samples have zero mobility.
Acceptance is calculated on the actual returned arrays, including the no-op.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter

from .spatial_alignment_guard import measure_spatial_artifacts
from .stage1_ray_guard import assess_stage1_rays


def storage_tolerance(upper, lower, median=0.):
    """Roundoff of two float32 elevations, in the same units as thickness."""
    a=np.asarray(upper,dtype=np.float32);b=np.asarray(lower,dtype=np.float32)
    return np.maximum(2*(np.abs(np.spacing(a))+np.abs(np.spacing(b))),
                      max(1e-7*max(abs(median),1e-6),1e-9))


def interval_metrics(values, surfaces, pairs):
    rows = []
    for p in pairs:
        gap = values[p.lower_index].astype(np.float64)-values[p.upper_index]
        fixed = surfaces[p.lower_index].known_mask & surfaces[p.upper_index].known_mask
        tol = storage_tolerance(values[p.upper_index],values[p.lower_index],p.median)
        rows.append(dict(
            crossings=int(np.count_nonzero((gap < 0) & ~fixed)),
            floor_violations=int(np.count_nonzero((gap < p.floor-tol) & ~fixed)) if p.active else 0,
            extreme_thickness=int(np.count_nonzero((gap > p.ceiling+tol) & ~fixed)) if p.active else 0,
            hard_anchor_conflicts=int(np.count_nonzero((gap < p.floor-tol) & fixed)) if p.active else 0,
            known_crossings=int(np.count_nonzero((gap < 0) & fixed)),
            known_extremes=int(np.count_nonzero((gap > p.ceiling+tol) & fixed)) if p.active else 0,
            soft_anomalies=0, coherence_error=0.))
    return rows


def totals(rows):
    fields=('crossings','floor_violations','extreme_thickness','hard_anchor_conflicts',
            'known_crossings','known_extremes','soft_anomalies')
    out={k:sum(r[k] for r in rows) for k in fields}
    out.update(coherence_error=0.,coherence_cells=0,max_normalized_p95_correction=0.)
    return out


def fixed_anchor_infeasibility(values, surfaces, pairs):
    """Non-adjacent consecutive fixed anchors can make free layers impossible.

    Adjacent fixed/fixed intervals are immutable input warnings. Free spans
    between fixed endpoints remain mandatory constraints and cannot be waived.
    """
    impossible=np.zeros(values[0].shape,bool)
    by_edge={(p.upper_index,p.lower_index):p for p in pairs}
    n=len(surfaces)
    for u in range(n-2):
        interior_fixed=np.zeros_like(impossible)
        lo=hi=0.
        for l in range(u+1,n):
            p=by_edge.get((l-1,l))
            if p is None or not p.active: break
            lo+=p.floor;hi+=p.ceiling
            if l>u+1:
                interior_fixed |= surfaces[l-1].known_mask
                endpoints=surfaces[u].known_mask & surfaces[l].known_mask & ~interior_fixed
                span=values[l].astype(np.float64)-values[u]
                tol=max(abs(lo),abs(hi),1e-6)*1e-7
                impossible |= endpoints & ((span < lo-tol)|(span > hi+tol))
    return int(impossible.sum())


def project(values, mobility, pairs, bounds, sweeps):
    """Weighted closest projection onto all interval constraints at every XY."""
    # The vertical problem is independent at each XY. Compact only offending
    # columns; feasible columns are already their unique closest projection.
    active=np.zeros(values.shape[1:],bool)
    for p,(lo,hi) in zip(pairs,bounds):
        if not p.active:continue
        u,l=p.upper_index,p.lower_index
        gap=values[l]-values[u]
        active |= ((gap<lo)|(gap>hi)) & ((mobility[u]+mobility[l])>0)
    if not active.any():return values.copy(),0
    if active.all():return _project_dense(values,mobility,pairs,bounds,sweeps)
    compact_bounds=[]
    for lo,hi in bounds:
        compact_bounds.append(tuple(float(b) if np.ndim(b)==0 else
            np.broadcast_to(b,active.shape)[active][None,:] for b in (lo,hi)))
    compact,count=_project_dense(values[:,active][:,None,:],mobility[:,active][:,None,:],
                                 pairs,compact_bounds,sweeps)
    z=values.copy();z[:,active]=compact[:,0,:]
    return z,count


def _project_dense(values, mobility, pairs, bounds, sweeps):
    z=values.copy()
    dual=[np.zeros(z.shape[1:],np.float64) for _ in pairs]
    tolerance=max(float(np.max(np.abs(z)))*1e-11,1e-10)
    for iteration in range(sweeps):
        movement=0.
        for j,p in enumerate(pairs):
            if not p.active: continue
            u,l=p.upper_index,p.lower_index
            mu,ml=mobility[u],mobility[l];den=mu+ml
            yu=z[u]+mu*dual[j];yl=z[l]-ml*dual[j]
            gap=yl-yu;lo,hi=bounds[j]
            d=np.divide(np.clip(gap,lo,hi)-gap,den,out=np.zeros_like(gap),where=den>0)
            nu=yu-mu*d;nl=yl+ml*d
            movement=max(movement,float(np.max(np.abs(nu-z[u]))),float(np.max(np.abs(nl-z[l]))))
            z[u]=nu;z[l]=nl;dual[j]=d
        if movement<tolerance: break
    return z,iteration+1


def correction_candidate(originals, surfaces, pairs, support, crop, settings, strength,local_context=False):
    base=np.stack([a[crop] for a in originals]).astype(np.float64)
    fixed=np.stack([s.known_mask[crop] for s in surfaces])
    free=(~fixed)&support[crop][None,...]
    scales=np.array([max(s.robust_scale,1e-6) for s in surfaces])
    scales=np.maximum(scales,np.median(scales)*.1)
    reliability=np.clip((np.median(scales)/scales)**2,.2,5.)
    confidence=np.stack([s.confidence[crop] for s in surfaces])
    weights=reliability[:,None,None]*(.5+.5*np.clip(confidence,0,1))
    mobility=np.where(free,1/weights,0.)
    h=surfaces[0].header
    dx,dy=max(abs(h.dx),1e-9),max(abs(h.dy),1e-9);cell=min(dx,dy)
    bad_stack=np.zeros(base.shape[1:],bool)
    for p in pairs:
        if p.active:
            g=base[p.lower_index]-base[p.upper_index]
            tol=storage_tolerance(base[p.upper_index],base[p.lower_index],p.median)
            bad_stack |= ((g<p.floor-tol)|(g>p.ceiling+tol))&(free[p.upper_index]|free[p.lower_index])
    bounds=[]
    for p in pairs:
        if not p.active:bounds.append((p.floor,p.ceiling));continue
        # Small interior margin is relative to thickness, not to dataset units.
        span=p.ceiling-p.floor
        margin=min(span*.001,max(span*1e-5,
            4*np.finfo(np.float32).eps*max(float(np.max(np.abs(base))),1e-6)))
        lo,hi=p.floor+margin,p.ceiling-margin
        if local_context:
            gap=base[p.lower_index]-base[p.upper_index]
            valid=(gap>=p.floor)&(gap<=p.ceiling)
            length=max(settings.repair_radius_cells/2,2.)*cell
            sigma=(max(length/dy,1.),max(length/dx,1.))
            weight=gaussian_filter(valid.astype('d'),sigma,mode='nearest')
            local=gaussian_filter(np.where(valid,gap,0.),sigma,mode='nearest')/np.maximum(weight,1e-12)
            supported=(weight>.03)&free.any(axis=0)
            high=np.minimum(hi,local+.2*(hi-local))
            low=np.maximum(lo,local-.2*(local-lo))
            # All intervals at an offending XY share the local context band:
            # moving one layer must not transfer a plateau to its neighbour.
            hi=np.where(supported&bad_stack,np.maximum(high,lo),hi)
            lo=np.where(supported&bad_stack,np.minimum(low,hi),lo)
        bounds.append((lo,hi))
    # A fixed span exactly on a bound is feasible without an interior margin.
    # Remove that numerical cushion only in those cells, never relax bounds.
    for u in range(len(surfaces)-2):
        interior_fixed=np.zeros(base.shape[1:],bool)
        for l in range(u+2,len(surfaces)):
            interior_fixed |= fixed[l-1]
            endpoints=fixed[u]&fixed[l]&~interior_fixed
            span=base[l]-base[u]
            lo=sum(bounds[j][0] for j in range(u,l))
            hi=sum(bounds[j][1] for j in range(u,l))
            tight=endpoints&((span<lo)|(span>hi))
            if tight.any():
                for j in range(u,l):
                    blo,bhi=bounds[j]
                    bounds[j]=(np.where(tight,pairs[j].floor,blo),np.where(tight,pairs[j].ceiling,bhi))
    gradients=[]
    for a in base:
        gy,gx=np.gradient(a,dy,dx);g=np.hypot(gx,gy)
        gradients.append(g/max(float(np.percentile(g,90)),1e-9))
    edge=1/(1+np.median(gradients,axis=0)**2)
    wx=.5*(edge[:,:-1]+edge[:,1:])*(cell/dx)**2
    wy=.5*(edge[:-1]+edge[1:])*(cell/dy)**2
    step=1/(float(weights.max())+8*strength)
    z,sweeps=project(base,mobility,pairs,bounds,settings.repair_projection_sweeps)
    used=0
    for used in range(settings.repair_iterations):
        delta=z-base
        gradient=weights*delta
        d=delta[:,:,1:]-delta[:,:,:-1]
        gradient[:,:,1:]+=strength*wx*d;gradient[:,:,:-1]-=strength*wx*d
        d=delta[:,1:]-delta[:,:-1]
        gradient[:,1:]+=strength*wy*d;gradient[:,:-1]-=strength*wy*d
        trial=z-step*gradient
        trial[~free]=base[~free]
        updated,count=project(trial,mobility,pairs,bounds,settings.repair_projection_sweeps)
        sweeps+=count
        change=float(np.max(np.abs(updated-z)));z=updated
        if change < max(float(np.max(np.abs(z)))*1e-9,1e-8):break
    result=[a.copy() for a in originals]
    for i,a in enumerate(result):
        a[crop]=z[i].astype(np.float32)
        a[surfaces[i].known_mask]=originals[i][surfaces[i].known_mask]
    return result,{'iterations':used+1,'projection_sweeps':sweeps,
                   'spatial_strength':strength,'crop_shape':list(base.shape[1:]),
                   'support_cells':int(support.sum()),'local_gap_context':bool(local_context),
                   'crop_window':[crop[0].start,crop[0].stop,crop[1].start,crop[1].stop]}


def assess(originals, candidate, surfaces, pairs, settings, baseline_rays=None):
    from .seam_guard import stack_metrics
    from .texture_guard import texture_retention
    counts=interval_metrics(candidate,surfaces,pairs);metrics=totals(counts)
    changed=np.zeros(originals[0].shape,bool)
    known_changed=0;budget_ok=True
    for i,(a,b,s) in enumerate(zip(originals,candidate,surfaces)):
        changed|=(a!=b)&~(np.isnan(a)&np.isnan(b))
        if s.known_values is not None:
            known_changed+=int(np.count_nonzero(b[s.known_mask]!=s.known_values[s.known_mask]))
        nearby=[p.median for p in pairs if i in (p.upper_index,p.lower_index) and p.active]
        scale=max(s.robust_scale,max(nearby,default=0.),1e-6)
        delta=np.abs(b.astype(np.float64)-a)
        budget_ok &= bool(float(delta.max()) <= settings.max_single_correction_fraction*scale)
    spatial_rows=[];plateaus=[];spatial_ok=True;texture_ok=True
    defects=np.zeros(originals[0].shape,bool)
    for p in pairs:
        if p.active:
            u,l=p.upper_index,p.lower_index
            g=originals[l]-originals[u]
            defects |= ((g<p.floor)|(g>p.ceiling)) & ~(surfaces[u].known_mask & surfaces[l].known_mask)
    if changed.any():
        yy,xx=np.nonzero(changed);halo=64
        crop=(slice(max(int(yy.min())-halo,0),min(int(yy.max())+halo+1,changed.shape[0])),
              slice(max(int(xx.min())-halo,0),min(int(xx.max())+halo+1,changed.shape[1])))
        maps=[(s.title,a,b,~s.known_mask,s.robust_scale,'surface')
              for s,a,b in zip(surfaces,originals,candidate)]
        for p in pairs:
            if p.active:
                u,l=p.upper_index,p.lower_index
                g0=originals[l]-originals[u];g1=candidate[l]-candidate[u]
                mask=~(surfaces[u].known_mask & surfaces[l].known_mask)
                maps.append((f'{p.upper_title} → {p.lower_title}',g0,g1,mask,max(p.median,1e-6),'thickness'))
        for name,a,b,mask,scale,kind in maps:
            if np.array_equal(a,b,equal_nan=True):continue
            m=measure_spatial_artifacts(a[crop],b[crop],mask[crop],scale)
            texture=texture_retention(a[crop],b[crop],mask[crop],defects[crop])
            texture_ok &= texture['passed']
            spatial_rows.append(dict(map=name,kind=kind,texture_retention=texture,**m))
            spatial_ok &= (m['stripe_ratio']<=settings.spatial_max_stripe_ratio and
                m['new_directional_energy']<=settings.spatial_max_new_directional_energy and
                m['gradient_artifact_area']<=settings.spatial_max_gradient_artifact_area and
                m['correction_roughness']<=settings.spatial_max_correction_roughness)
    for p in pairs:
        if not p.active:continue
        u,l=p.upper_index,p.lower_index
        mask=~(surfaces[u].known_mask&surfaces[l].known_mask)
        g0=originals[l]-originals[u];g1=candidate[l]-candidate[u]
        eps=max((p.ceiling-p.floor)*.0001,np.finfo(np.float32).eps*max(abs(p.ceiling),1e-6)*8)
        # Only newly flattened pixels count: legitimate pre-existing flat gaps
        # and pinch-outs must not turn a correct no-op into a rejection.
        near0=(np.abs(g0-p.floor)<eps)|(np.abs(g0-p.ceiling)<eps)
        near1=(np.abs(g1-p.floor)<eps)|(np.abs(g1-p.ceiling)<eps)
        fraction=float(np.count_nonzero(mask&near1&~near0)/max(int(mask.sum()),1))
        plateaus.append(dict(upper=p.upper_title,lower=p.lower_title,
            new_bound_fraction=fraction,constant_floor_fraction=fraction,
            adaptive_bound_fraction=fraction))
    relations=[dict(active=p.active,upper_index=p.upper_index,lower_index=p.lower_index,
                    upper=p.upper_title,lower=p.lower_title) for p in pairs]
    rays=assess_stage1_rays(candidate,[s.known_mask for s in surfaces],relations,
                           (abs(surfaces[0].header.dx),abs(surfaces[0].header.dy)))
    checks=dict(zero_crossings=metrics['crossings']==0,
        zero_floor_violations=metrics['floor_violations']==0,
        zero_extreme_thickness=metrics['extreme_thickness']==0,
        known_cells_preserved=known_changed==0,
        new_spatial_artifacts_absent=bool(spatial_ok),
        fine_structure_preserved=bool(texture_ok),
        existing_ray_guard_passed=bool(rays['passed']),
        no_new_bound_plateaus=all(p['new_bound_fraction']<=settings.max_new_bound_plateau_fraction for p in plateaus),
        correction_budget=bool(budget_ok),finite_output=all(np.isfinite(a).all() for a in candidate))
    # Reviewing an input cannot waive an absolute seam in the delivered map.
    # This also evaluates exact no-op outputs with already valid thicknesses.
    checks['measurement_forecast_interface_passed']=stack_metrics(candidate,surfaces,pairs)['passed']
    if settings.reference_reviewed and baseline_rays is not None:
        rows0=baseline_rays.get('intervals',[]);rows1=rays.get('intervals',[])
        ok=len(rows0)==len(rows1) and bool(rows0)
        for b,a in zip(rows0,rows1):
            ok &= bool(a.get('evaluated') and b.get('evaluated'))
            for metric in ('ray_fraction','worst_local_ray_fraction'):
                ok &= a.get(metric,1.) <= 1.10*b.get(metric,0.)+.005
            tiles0={(t['row'],t['col']):t['ray_fraction'] for t in b.get('worst_local_tiles',[])}
            for t in a.get('worst_local_tiles',[]):
                if t['ray_fraction']>.08:
                    ok &= t['ray_fraction'] <= 1.10*tiles0.get((t['row'],t['col']),.08)+.005
        checks.pop('existing_ray_guard_passed')
        checks['reviewed_reference_ray_nonregression']=bool(ok)
        rays['reference_reviewed']=True
        rays['nonregression_passed']=bool(ok)
        rays['baseline']=baseline_rays
    return metrics,checks,spatial_rows,plateaus,rays


def align_local_stack(surfaces,pairs,settings,progress=None,log=None):
    from .surface_alignment import _emit_progress,_emit_log
    originals=[s.values for s in surfaces]
    if len(surfaces)<2:raise ValueError('Для увязки нужны минимум две поверхности')
    shape=originals[0].shape
    if len(shape)!=2 or min(shape)<2:raise ValueError('Нужна двумерная сетка минимум 2×2')
    for s in surfaces:
        if not np.isfinite([s.header.dx,s.header.dy]).all() or s.header.dx<=0 or s.header.dy<=0:
            raise ValueError('Шаг XY-сетки должен быть положительным и конечным')
        if s.values.shape!=shape or s.known_mask.shape!=shape or s.confidence.shape!=shape:
            raise ValueError('Несовпадение размеров поверхностей, масок или confidence')
        if s.known_values is not None and s.known_values.shape!=shape:
            raise ValueError('Несовпадение размеров известных значений')
    issues=[];warnings=[]
    if len(pairs)!=len(surfaces)-1:issues.append('incomplete_interval_constraints')
    for s in surfaces:
        if s.values.shape!=originals[0].shape or not np.isfinite(s.values).all():
            issues.append('invalid_or_incomplete_surface:'+s.title)
        if s.known_values is None:issues.append('missing_source_values:'+s.title)
        elif not s.known_mask.any():issues.append('no_measured_anchor_data:'+s.title)
        elif not np.array_equal(s.values[s.known_mask],s.known_values[s.known_mask]):
            issues.append('stage1_changed_known_values:'+s.title)
    for i,p in enumerate(pairs):
        if (p.upper_index,p.lower_index)!=(i,i+1):issues.append('invalid_interval_order')
        if not p.active:issues.append('unresolved_interval:'+p.upper_title+'→'+p.lower_title)
        if not np.isfinite([p.floor,p.ceiling]).all() or p.floor<0 or p.ceiling<=p.floor:
            issues.append('invalid_interval_bounds')
    rows=interval_metrics(originals,surfaces,pairs);before=totals(rows)
    for p,c in zip(pairs,rows):
        if c['hard_anchor_conflicts'] or c['known_extremes'] or c['known_crossings']:
            warnings.append(dict(kind='immutable_input_interval_conflicts',upper=p.upper_title,
                lower=p.lower_title,below_minimum=c['hard_anchor_conflicts'],
                negative_thickness=c['known_crossings'],above_maximum=c['known_extremes']))
        if 'fallback' in p.source:warnings.append(dict(kind='bounds_inferred_from_forecast',upper=p.upper_title,lower=p.lower_title))
        if 'reviewed_reference_measured_envelope' in p.source:
            warnings.append(dict(kind='conservative_measured_thickness_envelope',upper=p.upper_title,
                lower=p.lower_title,statistical_ceiling=p.statistical_ceiling,
                enforced_ceiling=p.ceiling,reason='Quantile screening kept separately; reviewed input is not clipped below measured extremes'))
    if not issues:
        impossible=fixed_anchor_infeasibility(originals,surfaces,pairs)
        if impossible:issues.append(f'infeasible_fixed_anchor_spans:{impossible}')
    bad=np.zeros(originals[0].shape,bool)
    for p in pairs:
        if not p.active:continue
        u,l=p.upper_index,p.lower_index
        gap=originals[l].astype(np.float64)-originals[u]
        tol=storage_tolerance(originals[u],originals[l],p.median)
        bad|=((gap<p.floor-tol)|(gap>p.ceiling+tol)) & ~(surfaces[u].known_mask&surfaces[l].known_mask)
    baseline_rays=None
    if settings.reference_reviewed:
        relations=[dict(active=p.active,upper_index=p.upper_index,lower_index=p.lower_index,
                        upper=p.upper_title,lower=p.lower_title) for p in pairs]
        baseline_rays=assess_stage1_rays(originals,[s.known_mask for s in surfaces],relations,
                        (abs(surfaces[0].header.dx),abs(surfaces[0].header.dy)))
        warnings.append(dict(kind='user_reviewed_stage1_reference',
            reason='Input geometry retained; only newly introduced spatial artifacts are a veto'))
        if not baseline_rays['passed']:
            warnings.append(dict(kind='reference_absolute_ray_detector_flags',
                reason='Absolute detector flagged input texture; no automatic Stage 1 smoothing',
                intervals=[r for r in baseline_rays['intervals'] if r['blocked']]))
    trials=[];result=[a.copy() for a in originals];solver={};reasons=list(issues)
    _emit_progress(0,3,'Проверка исходных данных и ограничений',progress)
    if bad.any() and not issues:
        radius=max(int(settings.repair_radius_cells),2)
        h=surfaces[0].header;cell=min(abs(h.dx),abs(h.dy))
        support=distance_transform_edt(~bad,sampling=(abs(h.dy)/cell,abs(h.dx)/cell))<=radius
        yy,xx=np.nonzero(support)
        crop=(slice(max(int(yy.min())-1,0),min(int(yy.max())+2,bad.shape[0])),
              slice(max(int(xx.min())-1,0),min(int(xx.max())+2,bad.shape[1])))
        for strength,local_context in ((settings.repair_spatial_strength,False),
                                       (settings.repair_spatial_strength*4,True)):
            _emit_progress(1,3,'Локальная пространственная коррекция пачки',progress)
            candidate,solver=correction_candidate(originals,surfaces,pairs,support,crop,settings,strength,local_context)
            metrics,checks,spatial,plateaus,rays=assess(originals,candidate,surfaces,pairs,settings,baseline_rays)
            reasons=[k for k,v in checks.items() if not v]
            trials.append(dict(variant=f'local_xy_strength_{strength:g}_context_{local_context}',crossings=metrics['crossings'],
                extreme_thickness=metrics['extreme_thickness'],reasons=reasons,solver=solver))
            if not reasons:result=candidate;break
            _emit_log('Кандидат не принят: '+', '.join(reasons),log)
    _emit_progress(2,3,'Проверка фактических выходных поверхностей',progress)
    after,checks,spatial,plateaus,rays=assess(originals,result,surfaces,pairs,settings,baseline_rays)
    for row in rays.get('intervals',[]):
        if row.get('requires_input_warning'):
            warnings.append(dict(kind='artifact_detector_small_footprint',upper=row['upper'],
                                 lower=row['lower'],reason=row.get('reason')))
    checks['input_constraints_resolved']=not issues
    passed=all(checks.values()) and not reasons
    status=('READY_FOR_STAGE_3_WITH_INPUT_WARNINGS' if warnings else 'READY_FOR_STAGE_3') if passed else 'BLOCKED_STAGE_2'
    if not passed:reasons=sorted(set(reasons+[k for k,v in checks.items() if not v]))
    applied=passed and any(not np.array_equal(a,b) for a,b in zip(originals,result))
    reduction=lambda b,a:100*(b-a)/b if b else 0.
    before_score=1e8*before['crossings']+1e6*before['floor_violations']+1e3*before['extreme_thickness']
    after_score=1e8*after['crossings']+1e6*after['floor_violations']+1e3*after['extreme_thickness']
    gate=dict(passed=bool(passed),status=status,checks=checks,hard_repair_passed=bool(passed),
        scope='forecast_geometry_and_correction_artifacts',input_warnings=warnings,
        reason='; '.join(reasons) if reasons else 'All forecast constraints and spatial checks passed',
        prediction_accuracy_used_for_acceptance=False)
    _emit_log(status+': '+gate['reason'],log)
    _emit_progress(3,3,'Увязка завершена' if passed else 'Увязка заблокирована: причины в отчёте',progress)
    return result,dict(applied=bool(applied),no_alignment_required=bool(passed and not applied),
        before=before,after=after,before_score=before_score,best_score=after_score,
        improvement=dict(score_percent=reduction(before_score,after_score),
            floor_violations_percent=reduction(before['floor_violations'],after['floor_violations']),
            extreme_thickness_percent=reduction(before['extreme_thickness'],after['extreme_thickness']),
            soft_anomalies_percent=0.,coherence_error_percent=0.),
        closure_gate=gate,input_warnings=warnings,safety_reasons=reasons,
        spatial_guard=dict(enabled=True,passed=bool(checks['new_spatial_artifacts_absent']),
            after_repair=dict(maps=spatial),absolute_ray_guard=rays,trials=trials),
        floor_plateaus=plateaus,geometry_preserving=dict(mode='local_constrained_correction',**solver),
        candidate_diagnostics=dict(trials=trials,reasons=reasons),
        optimizer='weighted_local_stack_projection_v18',soft_target_used=False),{}
