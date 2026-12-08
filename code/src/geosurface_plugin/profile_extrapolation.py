"""Spatially coupled external continuation of limited point horizons.

Interior linear triangulation is fixed. The free residual from an affine trend
minimizes ||L r||² + t r'(-L)r + a||r||², on a padded grid. This is genuine
external continuation, not nearest-profile assignment. No hidden values enter
validation fits. The frozen interior is an interpolant, not new measurements.
"""
from __future__ import annotations
import hashlib,json,math,time
from types import SimpleNamespace
from dataclasses import asdict
from pathlib import Path
import numpy as np
from scipy.sparse import diags,kronsum,eye
from scipy.spatial import Delaunay,cKDTree
from scipy.interpolate import LinearNDInterpolator
import pyamg
from .grid_data import GridHeader
from .profile_data import load_horizons,order_by_prefix,coordinates_key
from .interprofile import export_grid,anchor_stencil,sample_grid,_metric,_json,align_profiles
from .local_stack_alignment import project

def target_grid(horizons,cfg,cell=None):
    cell=cfg.cell_size if cell is None else cell
    if cfg.target_bounds is None:
        low=np.min([s.xy.min(axis=0) for s in horizons],axis=0)-cfg.extrapolation_distance
        high=np.max([s.xy.max(axis=0) for s in horizons],axis=0)+cfg.extrapolation_distance
    else:
        xmin,xmax,ymin,ymax=map(float,cfg.target_bounds);low=np.array([xmin,ymin]);high=np.array([xmax,ymax])
        if not np.isfinite([*low,*high]).all() or np.any(high<=low):raise ValueError('target_bounds: xmin,xmax,ymin,ymax')
        data_low=np.min([s.xy.min(axis=0) for s in horizons],axis=0);data_high=np.max([s.xy.max(axis=0) for s in horizons],axis=0)
        if np.any(low>data_low) or np.any(high<data_high):raise ValueError('Область расчёта должна включать исходное покрытие и зону продолжения. Не обрезайте входные точки границами target_bounds.')
    low=np.floor(low/cell)*cell;high=np.ceil(high/cell)*cell
    nx,ny=(np.rint((high-low)/cell).astype(int)+1)
    if min(nx,ny)<3 or max(nx,ny)>32767 or nx*ny>cfg.plate_max_cells:raise ValueError('Сетка продолжения слишком велика. Увеличьте шаг или уменьшите область; лимит plate_max_cells защищает память.')
    return GridHeader(int(nx),int(ny),float(low[0]),float(high[0]),float(low[1]),float(high[1]))

def _padded(h,pad):
    return GridHeader(h.nx+2*pad,h.ny+2*pad,h.xmin-pad*h.dx,h.xmax+pad*h.dx,h.ymin-pad*h.dy,h.ymax+pad*h.dy)

def _laplacian(h):
    def axis(n,weight):
        d=np.full(n,-2.);d[[0,-1]]=-1
        return diags([np.ones(n-1),d,np.ones(n-1)],[-1,0,1],format='csr')*weight
    return kronsum(axis(h.nx,1.),axis(h.ny,(h.dx/h.dy)**2),format='csr')

def _joint_correction(raw,known,h,cfg,log,cancel):
    """Minimize displacement + XY roughness of displacement under gap constraints.

    Only the extrapolated correction is regularized, never the fixed interior.
    Each projected gradient iterate uses the shared Dykstra implementation.
    The final feasibility check is independent of the iteration count.
    """
    if np.any(np.diff(raw[:,known],axis=0)<-1e-8):raise ValueError('Внутренняя карта противоречит порядку горизонтов')
    m=raw.shape[0];pairs=[SimpleNamespace(active=True,upper_index=i,lower_index=i+1) for i in range(m-1)]
    mobility=np.broadcast_to((~known).astype('d'),raw.shape)
    # A numerical cushion prevents float32 conversion reintroducing crossings.
    cushion=float(4*abs(np.spacing(np.float32(np.max(abs(raw))))))
    lower=np.where(known,0.,cushion);bounds=[(lower,np.inf)]*(m-1)
    z,first=project(raw,mobility,pairs,bounds,100)
    if np.array_equal(z,raw):return z,dict(changed=False,iterations=0,converged=True)
    beta=(cfg.extrapolation_correction_length/min(h.dx,h.dy))**2;step=1/(1+8*beta);movement=np.inf
    scale=max(float(np.percentile(raw,95)-np.percentile(raw,5)),1.)
    tol=max(scale*1e-6,1e-5)
    for iteration in range(cfg.extrapolation_correction_iterations):
        if cancel():raise InterruptedError('Расчёт остановлен')
        delta=z-raw;grad=delta.copy()
        d=delta[:,:,1:]-delta[:,:,:-1];grad[:,:,1:]+=beta*d;grad[:,:,:-1]-=beta*d
        d=delta[:,1:]-delta[:,:-1];grad[:,1:]+=beta*d;grad[:,:-1]-=beta*d
        trial=z-step*grad;trial[:,known]=raw[:,known]
        updated,_=project(trial,mobility,pairs,bounds,50)
        movement=float(np.max(abs(updated-z)));z=updated
        if iteration%40==0:log(f'Согласование продолжения: {iteration+1}/{cfg.extrapolation_correction_iterations}, изменение {movement:.3g}')
        if movement<tol:break
    z,last=project(z,mobility,pairs,bounds,300)
    if np.any(np.diff(z,axis=0)<-1e-6):raise ValueError('Совместное продолжение не обеспечило допустимые мощности')
    log(f'Совместная плавная коррекция: проходов {iteration+1}, изменение {movement:.3g}')
    return z,dict(changed=True,iterations=iteration+1,converged=movement<tol,last_movement=movement,stopping_tolerance=tol,correction_length=cfg.extrapolation_correction_length,numerical_gap_cushion=cushion,final_feasibility_verified=True,objective='0.5 sum(delta^2) + 0.5 beta sum(neighbour_delta_difference^2), fixed interior, nonnegative gaps')

def continue_group(xy,z,h,cfg,log=lambda _:None,cancel=lambda:False):
    """One geometry and sparse solve hierarchy, several horizon right-hand sides."""
    z=np.asarray(z,float)
    if z.ndim==1:z=z[:,None]
    if len(xy)!=len(z) or not np.isfinite(z).all():raise ValueError('Некорректные значения продолжения')
    wh=_padded(h,cfg.plate_padding_cells)
    if wh.cell_count>cfg.plate_max_cells:raise ValueError('Сетка с техническим полем превышает plate_max_cells; увеличьте шаг')
    tri=Delaunay(xy);linear=LinearNDInterpolator(tri,z);n=wh.cell_count;m=z.shape[1]
    inside=np.zeros(wh.shape,bool);base=np.zeros((n,m));distance=np.empty(n,'f')
    center=xy.mean(axis=0);scale=max(float(np.ptp(xy,axis=0).max()),1.)
    coupled=bool(cfg.coupled_gap_extrapolation and m>1)
    if coupled and np.any(np.diff(z,axis=1)<-1e-8):raise ValueError('Подтверждённый порядок противоречит исходным отметкам')
    design=np.column_stack((np.ones(len(xy)),(xy-center)/scale));coef=np.linalg.lstsq(design,z,rcond=None)[0]
    trend=np.empty((n,m));tree=cKDTree(xy)
    for y0 in range(0,wh.ny,64):
        if cancel():raise InterruptedError('Расчёт остановлен')
        y1=min(y0+64,wh.ny);xx,yy=np.meshgrid(wh.x_coords(),wh.y_coords()[y0:y1]);p=np.column_stack((xx.ravel(),yy.ravel()));sl=slice(y0*wh.nx,y1*wh.nx)
        good=tri.find_simplex(p)>=0;inside[y0:y1]=good.reshape(y1-y0,wh.nx)
        v=np.zeros((len(p),m));v[good]=np.asarray(linear(p[good])).reshape(good.sum(),m);base[sl]=v
        trend[sl]=np.column_stack((np.ones(len(p)),(p-center)/scale))@coef
        distance[sl]=tree.query(p,workers=1)[0]
    known=inside.ravel();free=~known
    if known.sum()<4:raise ValueError('Недостаточно узлов внутри обучающего покрытия на выбранной сетке')
    fixed_physical=base[known].copy()
    log(f'Продолжение: закреплено {known.sum():,}, свободно {free.sum():,} узлов')
    # The weak screen damps far-field residuals toward the affine trend.
    # t and a scale with resolution to preserve their physical lengths.
    tension=cfg.plate_tension*(wh.dx/250.)**2
    screen=(wh.dx/max(cfg.extrapolation_distance*3,wh.dx*4))**4
    lap=_laplacian(wh);q=(lap@lap-tension*lap+screen*eye(n,format='csr')).tocsr()
    matrix=q[free][:,free].tocsr();coupling=q[free][:,known].tocsr()
    del q,lap
    solution=base.copy();rows=[]
    if free.any():
        # One smoothed-aggregation hierarchy is reused for every layer.
        random_state=np.random.get_state()
        try:
            np.random.seed(cfg.seed)
            solver=pyamg.smoothed_aggregation_solver(matrix,max_coarse=100,symmetry='symmetric')
        finally:np.random.set_state(random_state)
        rhs=-coupling@(base[known]-trend[known])
        for j in range(m):
            if cancel():raise InterruptedError('Расчёт остановлен')
            history=[];b=rhs[:,j]
            x=solver.solve(b,tol=cfg.plate_tolerance,maxiter=cfg.plate_max_iterations,accel='cg',residuals=history)
            rel=float(np.linalg.norm(matrix@x-b)/max(float(np.linalg.norm(b)),1.))
            converged=bool(np.isfinite(x).all() and rel<=cfg.plate_tolerance*1.1)
            rows.append(dict(iterations=max(len(history)-1,0),relative_residual=rel,converged=converged))
            if not converged:raise ValueError(f'Продолжение не сошлось для столбца {j}: residual={rel:.3g}. Результат не принят.')
            solution[free,j]=trend[free,j]+x;log(f'Слой {j+1}/{m}: итераций {rows[-1]["iterations"]}, невязка {rel:.2g}')
    else:rows=[dict(iterations=0,relative_residual=0.,converged=True) for _ in range(m)]
    solution[known]=fixed_physical
    base[known]=fixed_physical
    correction=dict(changed=False,iterations=0)
    if coupled:
        field=solution.reshape(wh.ny,wh.nx,m).transpose(2,0,1).copy()
        field,correction=_joint_correction(field,inside,wh,cfg,log,cancel)
        solution=field.transpose(1,2,0).reshape(n,m)
    pad=cfg.plate_padding_cells;crop=(slice(pad,pad+h.ny),slice(pad,pad+h.nx))
    maps=solution.reshape(wh.ny,wh.nx,m)[crop].transpose(2,0,1).astype('f')
    original=base.reshape(wh.ny,wh.nx,m)[crop].transpose(2,0,1).astype('f')
    mask=inside[crop];dist=distance.reshape(wh.shape)[crop]
    domain=dist<=cfg.extrapolation_distance
    maps[:,~domain]=np.nan
    region=np.where(domain,np.where(mask,1,2),0).astype('i1')
    if not np.array_equal(maps[:,mask&domain],original[:,mask&domain]):raise ValueError('Продолжение изменило закреплённую внутреннюю карту')
    return maps,region,dist,dict(solver=rows,known_interior_cells=int((mask&domain).sum()),external_cells=int((region==2).sum()),tension=tension,screening=screen,affine_coefficients_model_space=coef.tolist(),affine_center=center.tolist(),affine_scale=scale,work_grid=wh.to_dict(),interior_exact=True,coupled_gap_continuation=coupled,joint_correction=correction)

def directional_split(xy,direction,cfg):
    axis=direction//2;high=direction%2==1;p=xy[:,axis];cut=float(np.quantile(p,.75 if high else .25))
    train=(p<=cut-cfg.validation_buffer) if high else (p>=cut+cfg.validation_buffer)
    held=(p>cut) if high else (p<cut)
    return train,held,dict(direction=['west','east','south','north'][direction],cut_coordinate=cut,buffer=cfg.validation_buffer)

def validate_extrapolation(xy,z,h,cfg,log=lambda _:None,cancel=lambda:False):
    # No hidden values or interpolants are passed to continue_group.
    m=z.shape[1];errors=[[] for _ in range(m)];baselines=[[] for _ in range(m)];rows=[]
    cell=max(cfg.cell_size,math.ceil(math.sqrt(h.cell_count*cfg.cell_size**2/cfg.validation_max_cells)/cfg.cell_size)*cfg.cell_size)
    vh=GridHeader(int(round((h.xmax-h.xmin)/cell))+1,int(round((h.ymax-h.ymin)/cell))+1,h.xmin,h.xmax,h.ymin,h.ymax)
    rng=np.random.default_rng(cfg.seed)
    for d in range(cfg.forecast_validation_directions):
        if cancel():raise InterruptedError('Расчёт остановлен')
        train,held,row=directional_split(xy,d,cfg);row.update(training_points=int(train.sum()),withheld_points=int(held.sum()),validation_grid=vh.to_dict())
        if train.sum()<10 or held.sum()<10:row['skipped']='insufficient data';rows.append(row);continue
        tri=Delaunay(xy[train]);ids=np.flatnonzero(held);dist=cKDTree(xy[train]).query(xy[ids],workers=1)[0]
        external=(tri.find_simplex(xy[ids])<0)&(dist<=cfg.extrapolation_distance)
        ids=ids[external]
        row['eligible_external_points']=len(ids)
        if len(ids)>cfg.validation_samples:ids=np.sort(rng.choice(ids,cfg.validation_samples,replace=False))
        if len(ids)<10:row['skipped']='no supported external holdout';rows.append(row);continue
        log('Экстраполяционный тест '+row['direction']+': скрыто '+str(held.sum())+', внешних оценок '+str(len(ids)))
        # Identical grid construction but only training coordinates/values.
        prediction,region,dd,solve=continue_group(xy[train],z[train],vh,cfg,log,cancel)
        center=xy[train].mean(axis=0);scale=max(float(np.ptp(xy[train],axis=0).max()),1.)
        coef=np.linalg.lstsq(np.column_stack((np.ones(train.sum()),(xy[train]-center)/scale)),z[train],rcond=None)[0]
        affine=np.column_stack((np.ones(len(ids)),(xy[ids]-center)/scale))@coef
        distance=cKDTree(xy[train]).query(xy[ids],workers=1)[0];row['metrics']=[];row['affine_baseline']=[];row['distance_bins']=[]
        for j in range(m):
            pred=sample_grid(vh,prediction[j],xy[ids]);truth=z[ids,j];valid=np.isfinite(pred)
            row['metrics'].append(_metric(pred,truth));row['affine_baseline'].append(_metric(np.where(valid,affine[:,j],np.nan),truth))
            binrows=[]
            for lo,hi in zip([0,.2,.5],[.2,.5,1.]):
                take=(distance>lo*cfg.extrapolation_distance)&(distance<=hi*cfg.extrapolation_distance)
                binrows.append(dict(lower_distance=lo*cfg.extrapolation_distance,upper_distance=hi*cfg.extrapolation_distance,**_metric(pred[take],truth[take])))
            row['distance_bins'].append(binrows);errors[j].append((pred,truth));baselines[j].append((np.where(valid,affine[:,j],np.nan),truth))
        row['solver']=solve['solver'];row['all_test_points_outside_training_hull']=True;rows.append(row)
    metrics=[];baseline=[]
    for j in range(m):
        for store,out in [(errors,metrics),(baselines,baseline)]:
            pairs=store[j];out.append(_metric(np.concatenate([a for a,b in pairs]),np.concatenate([b for a,b in pairs])) if pairs else _metric(np.array([]),np.array([])))
    return dict(kind='withheld_outer_directional_caps',folds=rows,metrics=metrics,affine_baseline=baseline,validation_grid=vh.to_dict(),all_scores_external_to_training_hull=True,claims='Only supported distances and listed directions were tested; no proof for arbitrary farther continuation.')

def interface_diagnostics(z,region,h):
    jumps=[];reference=[];curves=[]
    for axis,step in [(0,h.dy),(1,h.dx)]:
        if axis==0:a,b,c=z[:-2],z[1:-1],z[2:];ra,rb,rc=region[:-2],region[1:-1],region[2:]
        else:a,b,c=z[:,:-2],z[:,1:-1],z[:,2:];ra,rb,rc=region[:,:-2],region[:,1:-1],region[:,2:]
        good=np.isfinite(a)&np.isfinite(b)&np.isfinite(c)
        for mask,j,r in [((ra==1)&(rb==1)&(rc==2),abs(c-b),abs(b-a)),((ra==2)&(rb==1)&(rc==1),abs(a-b),abs(c-b))]:
            use=good&mask;jumps.append(j[use]/step);reference.append(r[use]/step);curves.append(abs(c-2*b+a)[use]/step**2)
    j=np.concatenate(jumps);r=np.concatenate(reference);c=np.concatenate(curves)
    if len(j)<10:return dict(evaluated=False,passed=False,reason='insufficient finite hull-interface triples',edges=len(j))
    jp,rp,cp=map(float,[np.percentile(j,95),np.percentile(r,95),np.percentile(c,95)])
    floor=max(float(np.nanmax(abs(z)))*np.finfo('f').eps/min(h.dx,h.dy)*8,1e-10)
    return dict(evaluated=True,edges=len(j),jump_p95=jp,interior_edge_slope_p95=rp,slope_amplification=jp/max(rp,floor),curvature_p95=cp,slope_passed=jp<=max(1.5*rp,floor),passed=bool(jp<=max(1.5*rp,floor)),scope='interpolated-interior / extrapolated-exterior; not a measurement boundary')

def _validate_settings(cfg):
    for name in ['cell_size','extrapolation_distance','plate_tension','plate_tolerance']:
        if not math.isfinite(getattr(cfg,name)) or getattr(cfg,name)<=0:raise ValueError('Положительное конечное значение: '+name)
    if cfg.plate_padding_cells<2 or cfg.plate_max_iterations<1 or cfg.plate_max_cells<100 or cfg.validation_max_cells<100:raise ValueError('Неверные лимиты решателя')
    if not math.isfinite(cfg.extrapolation_correction_length) or cfg.extrapolation_correction_length<=0 or cfg.extrapolation_correction_iterations<1:raise ValueError('Неверная длина/число итераций пространственной коррекции')
    if cfg.forecast_validation_directions not in (2,4):raise ValueError('forecast_validation_directions: 2 или 4')
    if cfg.validation_buffer<0 or cfg.validation_samples<100:raise ValueError('Неверные параметры проверки')

def run_extrapolation(input_path,output,cfg,log=print,cancel=lambda:False):
    start=time.perf_counter();_validate_settings(cfg);out=Path(output)
    if out.exists():raise ValueError('Нужна новая папка результата')
    hh=order_by_prefix(load_horizons(input_path,cfg.value_field,cfg.assume_metric,cfg.nodata))
    if cfg.order:
        if len(cfg.order)!=len(hh) or set(cfg.order)!={s.name for s in hh}:raise ValueError('Порядок должен содержать все горизонты ровно один раз')
        byname={s.name:s for s in hh};hh=[byname[n] for n in cfg.order]
    if cfg.run_alignment and (not cfg.order_confirmed or len(hh)<2):raise ValueError('Для этапа 2 подтвердите порядок минимум двух горизонтов')
    if cfg.coupled_gap_extrapolation and len(hh)>1 and not cfg.order_confirmed:raise ValueError('Для совместной экстраполяции подтвердите порядок горизонтов снизу вверх. Для отдельных независимых поверхностей можно явно выключить coupled_gap_extrapolation.')
    h=target_grid(hh,cfg);out.mkdir(parents=True);source=out/'source_points';source.mkdir();(out/'zones').mkdir()
    _json(out/'project.json',dict(schema='geosurface.project.v1',task='profile_extrapolation',input=str(Path(input_path).resolve()),output=str(out.resolve()),settings=asdict(cfg),grid=h.to_dict()))
    records=[]
    for s in hh:
        path=source/(s.name+'.npz');np.savez_compressed(path,xy=s.xy,z=s.z,profile_ids=s.profile_ids if s.profile_ids is not None else np.array([],dtype=str))
        records.append(dict(name=s.name,points=len(s.z),crs=s.crs,source=s.source,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    _json(source/'manifest.json',records)
    log(f'ВНЕШНЯЯ ЭКСТРАПОЛЯЦИЯ: шаг {h.dx:g} м, сетка {h.nx} × {h.ny}, дальность до данных ≤ {cfg.extrapolation_distance:g} м')
    groups={}
    for i,s in enumerate(hh):groups.setdefault(coordinates_key(s.xy),[]).append(i)
    values=np.full((len(hh),*h.shape),np.nan,'f');zones=np.zeros(values.shape,'i1');anchors=np.zeros(values.shape,bool);layers=[None]*len(hh)
    for indices in groups.values():
        xy=hh[indices[0]].xy;z=np.column_stack([hh[i].z for i in indices])
        cv=validate_extrapolation(xy,z,h,cfg,log,cancel)
        maps,region,distance,solve=continue_group(xy,z,h,cfg,log,cancel)
        if not (region==2).any():raise ValueError('В заданной области нет узлов снаружи покрытия. Увеличьте область/дальность; интерполяция не будет выдана за экстраполяцию.')
        for j,i in enumerate(indices):
            values[i]=maps[j];zones[i]=region;anchors[i]=anchor_stencil(h,hh[i].xy)&np.isfinite(maps[j])
            export_grid(out/'zones'/(hh[i].name+'_zone.grd'),h,region)
            export_grid(out/'zones'/(hh[i].name+'_distance.grd'),h,np.where(region>0,distance,np.nan))
            layers[i]=dict(name=hh[i].name,source_points=len(hh[i].z),interior_cells=int((region==1).sum()),external_cells=int((region==2).sum()),method='screened_minimum_curvature_residual',continuation_space='joint_elevation_with_nonnegative_gaps' if solve['coupled_gap_continuation'] else 'independent_elevation',joint_correction=solve['joint_correction'],solver=solve['solver'][j],validation=cv,validation_column=j,grid_to_original_points=_metric(sample_grid(h,maps[j],hh[i].xy),hh[i].z),interface=interface_diagnostics(maps[j],region,h),interior_preserved_exactly=solve['interior_exact'],range=[float(np.nanmin(maps[j])),float(np.nanmax(maps[j]))])
    for i,s in enumerate(hh):export_grid(out/'Stage1/maps'/(s.name+'.grd'),h,values[i])
    final=values;stage2=None
    if cfg.run_alignment:
        log('Этап 2: проверка/проекция мощностей')
        final,stage2=align_profiles(values,anchors,hh,h,cfg,log,cancel)
        for i,s in enumerate(hh):
            export_grid(out/'Stage2/maps'/(s.name+'.grd'),h,final[i]);a=sample_grid(h,values[i],s.xy);b=sample_grid(h,final[i],s.xy);valid=np.isfinite(a)&np.isfinite(b)
            change=float(np.max(abs(a[valid]-b[valid]))) if valid.any() else None;layers[i]['stage2_point_evaluation_change']=change
            if change is not None and change!=0:raise ValueError('Увязка изменила оценку в исходных XY')
            layers[i]['final_interface']=interface_diagnostics(final[i],zones[i],h)
        for i in range(len(hh)-1):export_grid(out/'Stage2/thickness'/f'{i+1:02d}_interval.grd',h,final[i+1]-final[i])
    for r in records:
        if hashlib.sha256((source/(r['name']+'.npz')).read_bytes()).hexdigest()!=r['sha256']:raise ValueError('Исходные точки изменились')
    status='EXTRAPOLATION_REVIEW_REQUIRED'
    if stage2 and stage2['status']=='BLOCKED_STAGE2':status='BLOCKED_STAGE2'
    physical=[]
    for i in range(len(hh)-1):
        valid=np.isfinite(final[i])&np.isfinite(final[i+1]);g=final[i+1]-final[i];external=(zones[i]==2)|(zones[i+1]==2)
        physical.append(dict(interval=[hh[i].name,hh[i+1].name],crossings=int(((g<0)&valid).sum()),external_crossings=int(((g<0)&valid&external).sum()),evaluated_cells=int(valid.sum())))
    report=dict(schema='geosurface.profile_extrapolation.v1',task='profile_extrapolation',status=status,grid=h.to_dict(),settings=asdict(cfg),layers=layers,stage2=stage2,final_physical=physical,extrapolation_enabled=True,extrapolation_proof='Every external node is outside the Delaunay convex hull of supplied XY. Zone 2 is exported separately.',source_points_unchanged=True,export_grd_readback_exact=True,elapsed_seconds=time.perf_counter()-start,limitations=['No potential-field transforms or independent new measurements were supplied.','Validation withholds external directional caps, never scores interpolation points as extrapolation.','Validation grid can be coarser than output; its actual dimensions are reported.','A finite smooth continuation is a hypothesis, not confirmed geological truth.','Affine detrending, weak screening and a padded outer Neumann boundary are model assumptions, not observations.','Joint noncrossing continuation is guaranteed within each shared-XY group; different geometries require a separate stack check.'])
    _json(out/'quality_report.json',report);_preview_extrapolation(out,h,hh,values,final,zones,report,log)
    report['elapsed_seconds']=time.perf_counter()-start;_json(out/'quality_report.json',report);log('Готово: '+str(out.resolve()));return report

def _preview_extrapolation(out,h,hh,before,after,zones,report,log):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    import html
    (out/'previews').mkdir(exist_ok=True);parts=['<!doctype html><meta charset="utf-8"><title>GeoSurface — экстраполяция</title><style>body{font:17px Arial;color:#18324a;margin:30px auto;max-width:1500px;padding:0 20px}img{max-width:100%}td,th{border:1px solid #cbd8e1;padding:8px}table{border-collapse:collapse}</style><h1>Экстраполяция по ограниченным профильным данным</h1>']
    parts.append('<p>Слева исходные точки. В центре итоговая поверхность. Справа: синий — внутри выпуклой оболочки, оранжевый — настоящий внешний прогноз, белый — NODATA. Синяя область целиком не является измеренной. Единицы высот — VALUE источника.</p><p>Дальность до исходных точек: '+str(report['settings']['extrapolation_distance'])+' м. Шаг выдачи: '+str(h.dx)+' м. Численная сходимость не подтверждает геологическую точность.</p><table><tr><th>Горизонт</th><th>Внешних узлов</th><th>Внешний CV MAE</th><th>Внешний CV P95</th><th>MAE affine baseline</th><th>MAE переноса на GRD</th></tr>')
    for r in report['layers']:
        j=r['validation_column'];m=r['validation']['metrics'][j];b=r['validation']['affine_baseline'][j];fmt=lambda x:'не оценено' if x is None else f'{x:.2f}'
        parts.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['name'],r['external_cells'],fmt(m['mae']),fmt(m['p95']),fmt(b['mae']),fmt(r['grid_to_original_points']['mae'])])+'</tr>')
    parts.append('</table><p>Проверка скрывает внешние четверти покрытия в четырёх направлениях с защитной полосой. В отчёт попадают только точки снаружи оболочки обучения и в пределах выбранной дальности. Проверочная сетка может быть грубее итоговой, фактический шаг указан в JSON.</p><p>При подтверждённом порядке совместная коррекция продолжения обеспечивает неотрицательные мощности. Сглаживается поле поправки, а внутренняя карта закреплена. Число итераций и достижение критерия остановки указаны отдельно от проверки конечной допустимости.</p>')
    if report.get('final_physical'):
        parts.append('<h2>Мощности на выданных картах</h2><table><tr><th>Интервал</th><th>Пересечений всего</th><th>Из них во внешнем прогнозе</th></tr>')
        for r in report['final_physical']:parts.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [' / '.join(r['interval']),r['crossings'],r['external_crossings']])+'</tr>')
        parts.append('</table>')
    if report.get('stage2'):parts.append('<p>Статус этапа 2: '+html.escape(report['stage2']['status'])+'. Контроль опор исходных точек и изменения пространственного рисунка — в отчёте.</p>')
    ext=[h.xmin/1000,h.xmax/1000,h.ymin/1000,h.ymax/1000]
    for i,s in enumerate(hh):
        log('Превью экстраполяции '+s.name);fig,axes=plt.subplots(1,3,figsize=(17,6),layout='constrained');lo=float(np.nanmin(after[i]));hi=float(np.nanmax(after[i]))
        axes[0].scatter(s.xy[::4,0]/1000,s.xy[::4,1]/1000,c=s.z[::4],s=.2,cmap='viridis',vmin=lo,vmax=hi);axes[0].set_title(s.name+' / исходные точки')
        im=axes[1].imshow(after[i],origin='lower',extent=ext,cmap='viridis',vmin=lo,vmax=hi);axes[1].set_title('Поверхность с экстраполяцией');fig.colorbar(im,ax=axes[:2],label='VALUE',shrink=.85)
        cm=ListedColormap(['white','#276b91','#ee9b45']);axes[2].imshow(zones[i],origin='lower',extent=ext,cmap=cm,norm=BoundaryNorm([-.5,.5,1.5,2.5],3));axes[2].set_title('Синий: внутри / оранжевый: снаружи')
        for ax in axes:ax.set_xlim(ext[:2]);ax.set_ylim(ext[2:]);ax.set_aspect('equal');ax.set_xlabel('X, km');ax.set_ylabel('Y, km')
        file='previews/'+s.name+'.png';fig.savefig(out/file,dpi=125);plt.close(fig);parts.append('<h2>'+html.escape(s.name)+'</h2><img src="'+html.escape(file,quote=True)+'">')
    parts.append('<p>Статус: '+html.escape(report['status'])+'. Подробные ошибки по направлениям и расстояниям, невязки решателя, контроль стыка и Stage2 — в quality_report.json.</p>');(out/'index.html').write_text('\n'.join(parts),encoding='utf-8')
