"""Interprofile Stage1 and masked Stage2, sharing GeoSurface grid/projection code.

Interpolation stays inside support; external tasks dispatch to profile_extrapolation.
A gridded sample is not an original measurement.
Original off-grid points are retained separately and their grid residuals audited.
"""
from __future__ import annotations
import csv, hashlib, json, math, shutil, time
from dataclasses import dataclass, asdict
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.interpolate import LinearNDInterpolator, CloughTocher2DInterpolator, RegularGridInterpolator
from scipy.spatial import Delaunay, cKDTree
from scipy.ndimage import binary_erosion
from .grid_data import GridHeader, read_grd, headers_equal
from .profile_data import load_horizons, coordinates_key, order_by_prefix
from .local_stack_alignment import project, storage_tolerance
from .reference_geometry_guard import reference_geometry_retention
from .texture_guard import texture_retention
from .spatial_alignment_guard import measure_spatial_artifacts

@dataclass
class ProfileSettings:
    operation: str = 'interpolation'
    coupled_gap_extrapolation: bool = True
    extrapolation_correction_length: float = 1000.
    extrapolation_correction_iterations: int = 600
    extrapolation_distance: float = 5000.
    target_bounds: list | None = None
    plate_tension: float = .05
    plate_padding_cells: int = 8
    plate_max_cells: int = 1_200_000
    plate_tolerance: float = 1e-6
    plate_max_iterations: int = 200
    forecast_validation_directions: int = 4
    validation_max_cells: int = 180_000
    cell_size: float = 100.
    support_distance: float = 5000.
    validation_block: float = 6000.
    validation_buffer: float = 200.
    folds: int = 3
    validation_samples: int = 8000
    method: str = 'auto'
    value_field: str = 'VALUE'
    assume_metric: bool = False
    nodata: float | None = None
    order: list | None = None
    order_confirmed: bool = False
    run_alignment: bool = False
    bounds: list | None = None
    seed: int = 2026
    max_cells: int = 8_000_000
    max_correction_fraction: float = .72

def _metric(pred,truth):
    v=np.isfinite(pred)&np.isfinite(truth)
    if not v.any():return {'evaluated':0,'coverage':0.,'mae':None,'rmse':None,'bias':None,'p80':None,'p95':None}
    e=pred[v]-truth[v]
    return dict(evaluated=int(v.sum()),coverage=float(v.mean()),mae=float(np.mean(abs(e))),rmse=float(np.sqrt(np.mean(e*e))),bias=float(e.mean()),p80=float(np.percentile(abs(e),80)),p95=float(np.percentile(abs(e),95)))

def validation_split(xy,fold,cfg,profile_ids=None):
    if profile_ids is not None:
        groups=np.unique(profile_ids);rng=np.random.default_rng(cfg.seed);rng.shuffle(groups)
        held=np.isin(profile_ids,groups[fold::cfg.folds]);kind='explicit_profile_holdout_with_buffer'
    else:
        ij=np.floor((xy-xy.min(axis=0))/cfg.validation_block).astype('i8')
        # Entire spatial blocks have one label. Never random neighbouring points.
        held=(ij[:,0]+2*ij[:,1])%cfg.folds==fold;kind='spatial_block_holdout_with_buffer_no_profile_ids'
    train=~held
    if held.any() and train.any():
        d=cKDTree(xy[held]).query(xy[train],workers=1)[0]
        ti=np.flatnonzero(train);train[ti[d<=cfg.validation_buffer]]=False
    return train,held,kind

def _fit(method,tri,z):
    return LinearNDInterpolator(tri,z,fill_value=np.nan) if method=='linear' else CloughTocher2DInterpolator(tri,z,fill_value=np.nan,tol=1e-5,maxiter=300)

def cross_validate(xy,z,ids,cfg,log=lambda _:None,cancel=lambda:False):
    methods=['linear','cubic'];errs={m:[[] for _ in range(z.shape[1])] for m in methods};rows=[]
    rng=np.random.default_rng(cfg.seed)
    for fold in range(cfg.folds):
        if cancel():raise InterruptedError('Расчёт остановлен')
        train,held,kind=validation_split(xy,fold,cfg,ids)
        row=dict(fold=fold,kind=kind,training_points=int(train.sum()),held_points=int(held.sum()),buffer=cfg.validation_buffer)
        if train.sum()<10 or held.sum()<10:row['skipped']='insufficient training or holdout';rows.append(row);continue
        chosen=np.flatnonzero(held)
        if len(chosen)>cfg.validation_samples:chosen=np.sort(rng.choice(chosen,cfg.validation_samples,replace=False))
        tri=Delaunay(xy[train]);d=cKDTree(xy[train]).query(xy[chosen],workers=1)[0]
        # Compare candidates on exactly the SAME validation positions.
        eligible=(tri.find_simplex(xy[chosen])>=0)&(d<=cfg.support_distance)
        chosen=chosen[eligible];row['tested_points']=len(chosen)
        row['eligible_fraction']=float(eligible.mean()) if len(eligible) else 0.
        if len(chosen)<10:row['skipped']='insufficient supported holdout';rows.append(row);continue
        log(f'Проверка {fold+1}/{cfg.folds}: обучение {train.sum()}, скрыто {held.sum()}, оценка {len(chosen)}')
        row['methods']={}
        for method in methods:
            pred=np.asarray(_fit(method,tri,z[train])(xy[chosen])).reshape(len(chosen),z.shape[1])
            row['methods'][method]=[_metric(pred[:,j],z[chosen,j]) for j in range(z.shape[1])]
            for j in range(z.shape[1]):errs[method][j].append((pred[:,j],z[chosen,j]))
        rows.append(row)
    summary={};selected=[]
    for m in methods:
        summary[m]=[]
        for j in range(z.shape[1]):
            pairs=errs[m][j]
            summary[m].append(_metric(np.concatenate([p[0] for p in pairs]),np.concatenate([p[1] for p in pairs])) if pairs else _metric(np.array([]),np.array([])))
    for j in range(z.shape[1]):
        a,b=summary['linear'][j],summary['cubic'][j]
        adequate=lambda r:r['evaluated']>=100 and r['coverage']>=.95
        score=lambda r:r['p80']+.28*r['p95']
        # Cubic must improve by at least 10% to justify its overshoot risk.
        auto='cubic' if adequate(a) and adequate(b) and score(b)<.9*score(a) else 'linear'
        selected.append(auto if cfg.method=='auto' else cfg.method)
    return dict(folds=rows,metrics=summary,selected=selected,selection='P80 + .28 P95; cubic requires 10% improvement',claims='Holdout accuracy within supported convex hull; no extrapolation guarantee')

def make_grid(horizons,cfg):
    lo=np.min([s.xy.min(axis=0) for s in horizons],axis=0);hi=np.max([s.xy.max(axis=0) for s in horizons],axis=0)
    lo=np.floor(lo/cfg.cell_size)*cfg.cell_size;hi=np.ceil(hi/cfg.cell_size)*cfg.cell_size
    nx,ny=(np.rint((hi-lo)/cfg.cell_size).astype(int)+1)
    if max(nx,ny)>32767 or nx*ny>cfg.max_cells:raise ValueError('Сетка слишком велика. Увеличьте шаг или лимит max_cells.')
    return GridHeader(int(nx),int(ny),*map(float,(lo[0],hi[0],lo[1],hi[1])))

def export_grid(path,h,z):
    import struct
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arr=np.asarray(z,dtype='f');finite=arr[np.isfinite(arr)]
    if not len(finite):raise ValueError('Пустой результат '+str(path))
    tmp=path.with_suffix('.grd.tmp')
    with tmp.open('wb') as f:
        f.write(struct.pack('<4shh6d',b'DSBB',h.nx,h.ny,h.xmin,h.xmax,h.ymin,h.ymax,float(finite.min()),float(finite.max())))
        f.write(np.where(np.isfinite(arr),arr,np.float32(1.70141e38)).astype('<f4').tobytes())
    tmp.replace(path);hh,v=read_grd(path)
    if not headers_equal(h,hh) or not np.array_equal(arr,v,equal_nan=True):raise ValueError('Ошибка повторного чтения '+str(path))

def anchor_stencil(h,xy):
    x=(xy[:,0]-h.xmin)/h.dx;y=(xy[:,1]-h.ymin)/h.dy
    ix=np.floor(x).astype(int);iy=np.floor(y).astype(int);mask=np.zeros(h.shape,bool)
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        xx=ix+dx;yy=iy+dy;good=(xx>=0)&(xx<h.nx)&(yy>=0)&(yy<h.ny);mask[yy[good],xx[good]]=True
    return mask

def sample_grid(h,z,xy):
    return RegularGridInterpolator((h.y_coords(),h.x_coords()),z,bounds_error=False,fill_value=np.nan)(xy[:,::-1])

def _json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def _bounds(cfg,n):
    if cfg.bounds is None:return [(0.,np.inf)]*(n-1)
    if len(cfg.bounds)!=n-1:raise ValueError('Нужно по одной паре границ на каждый интервал')
    out=[]
    for row in cfg.bounds:
        lo=float(row[0]);hi=np.inf if row[1] is None else float(row[1])
        if not np.isfinite(lo) or lo<0 or hi<=lo or np.isnan(hi):raise ValueError('Неверный интервал мощности')
        out.append((lo,hi))
    return out

def align_profiles(values,anchors,horizons,h,cfg,log=lambda _:None,cancel=lambda:False):
    if not cfg.order_confirmed:raise ValueError('Для Stage2 подтвердите порядок горизонтов')
    valid=np.isfinite(values).all(axis=0)
    if not valid.any():raise ValueError('Нет общей области всех горизонтов для увязки')
    pairs=[SimpleNamespace(active=True,upper_index=i,lower_index=i+1) for i in range(len(horizons)-1)];bounds=_bounds(cfg,len(horizons))
    base=values[:,valid][:,None,:].astype('d');mobility=(~anchors[:,valid])[:,None,:].astype('d')
    final,iterations=project(base,mobility,pairs,bounds,300)
    result=values.copy();result[:,valid]=final[:,0,:].astype('f')
    counts=[];physical=True
    for i,(lo,hi) in enumerate(bounds):
        b=values[i+1,valid]-values[i,valid];a=result[i+1,valid]-result[i,valid]
        tol=storage_tolerance(result[i,valid],result[i+1,valid]);fixed=anchors[i,valid]&anchors[i+1,valid]
        bad=(a<lo-tol)|(a>hi+tol);cross=(a<0)
        row=dict(interval=[horizons[i].name,horizons[i+1].name],before=int(np.count_nonzero((b<lo)|(b>hi))),after=int(bad.sum()),crossings_after=int(cross.sum()),protected_stencil_conflicts=int((bad&fixed).sum()),lower=lo,upper=None if np.isinf(hi) else hi)
        counts.append(row);physical &= not bad.any() and not cross.any()
    preserved=np.array_equal(result[anchors],values[anchors],equal_nan=True)
    geometry=[];spatial_ok=True
    allmaps=[(s.name,values[i],result[i]) for i,s in enumerate(horizons)]
    # Interval guards too: individually small corrections may add up in thickness.
    allmaps.extend((f'{horizons[i].name} / {horizons[i+1].name}',values[i+1]-values[i],result[i+1]-result[i]) for i in range(len(horizons)-1))
    for name,b,a in allmaps:
        if cancel():raise InterruptedError('Расчёт остановлен')
        domain=np.isfinite(b)&np.isfinite(a)
        changed=domain&(a!=b)
        if not changed.any():geometry.append(dict(map=name,passed=True,reason='exact_noop'));continue
        log('Пространственный контроль: '+name)
        # Padding never enters scoring: conservative 64-cell mask erosion.
        finite_mask=binary_erosion(domain,iterations=64,border_value=0)
        bf=np.where(domain,b,0);af=np.where(domain,a,0)
        ref=reference_geometry_retention(bf,af,domain)
        texture=texture_retention(bf,af,domain)
        scale=max(float(np.percentile(b[domain],95)-np.percentile(b[domain],5)),1e-6)
        spatial=measure_spatial_artifacts(bf,af,finite_mask,scale)
        evaluated=sum(r['evaluated_cells'] for r in ref['scales'])
        budget=float(np.max(abs(a[domain]-b[domain])))/scale
        passed=bool(evaluated>0 and ref['passed'] and texture['passed'] and budget<=cfg.max_correction_fraction and spatial['stripe_ratio']<=1.10 and spatial['new_directional_energy']<=.008 and spatial['gradient_artifact_area']<=.01 and spatial['correction_roughness']<=1.5)
        geometry.append(dict(map=name,passed=passed,reference=ref,texture=texture,spatial=spatial,max_normalized_correction=budget,evaluated_support=int(finite_mask.sum())));spatial_ok &= passed
    return result,dict(status='ALIGNED_PROFILE_STENCILS_PRESERVED' if physical and preserved and spatial_ok else 'BLOCKED_STAGE2',intervals=counts,projection_iterations=iterations,stencil_values_preserved=preserved,geometry=geometry,shared_domain_cells=int(valid.sum()),outside_shared_domain='unchanged',measurement_claim='Original off-grid points retained separately. Frozen grid stencils preserve Stage1 sample residuals, not zero residuals.')

def run_interprofile(input_path,output,cfg=None,log=print,cancel=lambda:False):
    cfg=cfg or ProfileSettings();start=time.perf_counter();out=Path(output)
    if cfg.operation=='extrapolation':
        from .profile_extrapolation import run_extrapolation
        return run_extrapolation(input_path,output,cfg,log,cancel)
    if cfg.operation!='interpolation':raise ValueError('operation: interpolation или extrapolation')
    if cfg.cell_size<=0 or cfg.support_distance<=0 or cfg.validation_block<=0 or cfg.validation_buffer<0 or cfg.folds<2 or cfg.validation_samples<100:raise ValueError('Неверные размеры сетки/проверки')
    if cfg.method not in ('auto','linear','cubic'):raise ValueError('Метод: auto, linear или cubic')
    if out.exists():raise ValueError('Укажите новую папку результата, чтобы не смешать запуски')
    horizons=order_by_prefix(load_horizons(input_path,cfg.value_field,cfg.assume_metric,cfg.nodata))
    if cfg.order:
        if len(set(cfg.order))!=len(horizons) or set(cfg.order)!={s.name for s in horizons}:raise ValueError('Порядок должен содержать каждый горизонт ровно один раз')
        byname={s.name:s for s in horizons};horizons=[byname[n] for n in cfg.order]
    if cfg.run_alignment and (not cfg.order_confirmed or len(horizons)<2):raise ValueError('Для Stage2 нужны минимум 2 горизонта и подтверждённый порядок')
    if cfg.run_alignment:_bounds(cfg,len(horizons))
    h=make_grid(horizons,cfg);out.mkdir(parents=True)
    _json(out/'project.json',dict(schema='geosurface.project.v1',task='interprofile',input=str(Path(input_path).resolve()),output=str(out.resolve()),settings=asdict(cfg),grid=h.to_dict(),horizon_order=[s.name for s in horizons]))
    source=out/'source_points';source.mkdir()
    source_rows=[]
    for s in horizons:
        path=source/(s.name+'.npz');np.savez_compressed(path,xy=s.xy,z=s.z,profile_ids=s.profile_ids if s.profile_ids is not None else np.array([],dtype=str))
        source_rows.append(dict(name=s.name,points=len(s.z),source=s.source,rejected_records=s.rejected_records,crs=s.crs,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),profile_ids_supplied=s.profile_ids is not None))
    _json(source/'manifest.json',source_rows)
    log(f'Сетка {h.nx} × {h.ny}; горизонтов {len(horizons)}; внешняя экстраполяция отключена')
    values=np.full((len(horizons),h.ny,h.nx),np.nan,'f');anchors=np.zeros(values.shape,bool);layers=[None]*len(horizons);groups={}
    for i,s in enumerate(horizons):groups.setdefault(coordinates_key(s.xy),[]).append(i)
    for indices in groups.values():
        s=horizons[indices[0]];xy=s.xy;z=np.column_stack([horizons[i].z for i in indices]);log('Общая геометрия: '+', '.join(horizons[i].name for i in indices))
        ids=s.profile_ids
        if any((horizons[i].profile_ids is None)!=(ids is None) or (ids is not None and not np.array_equal(horizons[i].profile_ids,ids)) for i in indices):ids=None
        cv=cross_validate(xy,z,ids,cfg,log,cancel);tri=Delaunay(xy);tree=cKDTree(xy)
        funcs={m:_fit(m,tri,z) for m in set(cv['selected'])|{'linear'}}
        selected=list(cv['selected']);domain_count=0;fallback=[0]*len(indices)
        for y0 in range(0,h.ny,64):
            if cancel():raise InterruptedError('Расчёт остановлен')
            y1=min(y0+64,h.ny);xx,yy=np.meshgrid(h.x_coords(),h.y_coords()[y0:y1]);pts=np.column_stack((xx.ravel(),yy.ravel()))
            near=tree.query(pts,workers=1)[0];good=(near<=cfg.support_distance)&(tri.find_simplex(pts)>=0);domain_count+=int(good.sum())
            q=pts[good];preds={m:np.asarray(fn(q)).reshape(len(q),len(indices)) for m,fn in funcs.items()} if len(q) else {}
            for j,i in enumerate(indices):
                tile=np.full(len(pts),np.nan,'f')
                if len(q):
                    a=preds[selected[j]][:,j].copy();lo,hi=np.percentile(z[:,j],[0,100]);margin=.05*max(hi-lo,1e-6)
                    bad=(~np.isfinite(a))|(a<lo-margin)|(a>hi+margin)
                    if bad.any() and selected[j]=='cubic':
                        # A continuous whole-layer fallback is applied below, never a hard spatial seam.
                        fallback[j]+=int(bad.sum())
                    tile[good]=a
                values[i,y0:y1]=tile.reshape(y1-y0,h.nx)
            if y0%512==0:log(f'Построено строк {y1}/{h.ny}')
        for j,i in enumerate(indices):
            if fallback[j]>0:
                log('Кубический кандидат имеет выбросы: весь горизонт заменяется на проверенный linear, '+horizons[i].name)
                for y0 in range(0,h.ny,64):
                    y1=min(y0+64,h.ny);xx,yy=np.meshgrid(h.x_coords(),h.y_coords()[y0:y1]);pts=np.column_stack((xx.ravel(),yy.ravel()));mask=np.isfinite(values[i,y0:y1]).ravel();tile=np.full(len(pts),np.nan,'f')
                    if mask.any():tile[mask]=np.asarray(funcs['linear'](pts[mask])).reshape(mask.sum(),len(indices))[:,j]
                    values[i,y0:y1]=tile.reshape(y1-y0,h.nx)
                selected[j]='linear'
            anchors[i]=anchor_stencil(h,horizons[i].xy)&np.isfinite(values[i])
            residual=_metric(sample_grid(h,values[i],horizons[i].xy),horizons[i].z)
            layers[i]=dict(name=horizons[i].name,source_points=len(horizons[i].z),domain_cells=int(np.isfinite(values[i]).sum()),selected_method=selected[j],cubic_outlier_nodes=fallback[j],validation=cv,validation_column=j,grid_to_original_points=residual,stencil_cells=int(anchors[i].sum()))
    for i,s in enumerate(horizons):export_grid(out/'Stage1/maps'/(s.name+'.grd'),h,values[i])
    stage2=None;final=values
    if cfg.run_alignment:
        log('Stage2: общая вертикальная проекция с защитой интерполяционных опор исходных точек')
        final,stage2=align_profiles(values,anchors,horizons,h,cfg,log,cancel)
        for i,s in enumerate(horizons):
            export_grid(out/'Stage2/maps'/(s.name+'.grd'),h,final[i])
            a=sample_grid(h,values[i],s.xy);b=sample_grid(h,final[i],s.xy);valid=np.isfinite(a)&np.isfinite(b)
            layers[i]['stage2_point_evaluation_change']=float(np.max(abs(a[valid]-b[valid]))) if valid.any() else None
            if valid.any() and not np.array_equal(a[valid],b[valid]):raise ValueError('Stage2 изменил значение интерполяции в исходной точке')
        for i in range(len(horizons)-1):export_grid(out/'Stage2/thickness'/f'{i+1:02d}_interval.grd',h,final[i+1]-final[i])
    # Independent checks on the ACTUAL exported arrays, not just interpolator values.
    for row in source_rows:
        if hashlib.sha256((source/(row['name']+'.npz')).read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Изменился архив исходных точек')
    report=dict(schema='geosurface.interprofile.v1',task='interprofile',status='INTERPROFILE_REVIEW_REQUIRED' if stage2 is None or stage2['status']!='BLOCKED_STAGE2' else 'BLOCKED_STAGE2',elapsed_seconds=time.perf_counter()-start,grid=h.to_dict(),settings=asdict(cfg),layers=layers,stage2=stage2,source_points_unchanged=True,export_grd_readback_exact=True,extrapolation_enabled=False,domain='per-layer convex hull AND maximum distance to observations',limitations=['No profile IDs: buffered spatial-block CV instead of whole-profile CV, unless PROFILE_ID supplied.','Rasterization of off-grid points has nonzero residuals; see grid_to_original_points.','No geological readiness is inferred from numerical completion.','Unsupported space is NODATA, not zero elevation.'])
    _json(out/'quality_report.json',report)
    _previews(out,h,horizons,values,final,report,log)
    report['elapsed_seconds']=time.perf_counter()-start;_json(out/'quality_report.json',report)
    log('Готово: '+str(out.resolve()));return report

def _previews(out,h,horizons,before,after,report,log):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import html
    (out/'previews').mkdir(exist_ok=True);parts=['<!doctype html><meta charset="utf-8"><title>GeoSurface: межпрофильное восстановление</title><style>body{font:17px Arial;max-width:1450px;margin:30px auto;padding:0 20px;color:#18324a}td,th{border:1px solid #ccd5dc;padding:9px;text-align:left}table{border-collapse:collapse}img{max-width:100%}</style><h1>Восстановление между профилями</h1><p>Слева Stage1, справа результат Stage2 (или тот же Stage1, если увязка выключена). Белый цвет: вне области поддержки. Цветные точки: исходные отметки. Единицы VALUE сохраняются из источника.</p>']
    parts.append('<h2>Что проверено</h2><p>Внешняя экстраполяция отключена. Область выдачи ограничена выпуклой оболочкой данных и расстоянием до ближайшей точки '+str(report['settings']['support_distance'])+' м. За её пределами GRD содержит NODATA.</p><p>CV оценивает восстановление скрытых блоков/профилей. Ошибка переноса на сетку сравнивает готовый GRD с исходными точками и не является независимой точностью прогноза. У геолога должны быть отдельные допустимые пороги ошибок.</p><table><tr><th>Горизонт</th><th>Метод</th><th>CV MAE</th><th>CV P95</th><th>Перенос на GRD: MAE</th><th>Точек в аудите</th></tr>')
    for row in report['layers']:
        j=row['validation_column']
        m=row['validation']['metrics'][row['selected_method']][j];res=row['grid_to_original_points'];fmt=lambda v:'не оценено' if v is None else f'{v:.2f}'
        parts.append('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [row['name'],row['selected_method'],fmt(m['mae']),fmt(m['p95']),fmt(res['mae']),str(res['evaluated'])+'/'+str(row['source_points'])])+'</tr>')
    parts.append('</table><p>Кубический кандидат при выбросах заменяется линейным на всём горизонте, чтобы не создавать границу переключения методов. Подробные метрики обоих кандидатов сохранены в JSON.</p>')
    if report['stage2']:
        parts.append('<h2>Увязка</h2><p>'+html.escape(report['stage2']['status'])+'</p><table><tr><th>Интервал</th><th>Нарушений до</th><th>После</th><th>Пересечений после</th></tr>')
        for r in report['stage2']['intervals']:parts.append('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [' / '.join(r['interval']),r['before'],r['after'],r['crossings_after']])+'</tr>')
        parts.append('</table><p>Опоры исходных точек защищены. Ошибка переноса на сетку от Stage2 не увеличивается. Если нарушений нет, увязка сохраняет карты точно.</p>')
    for i,s in enumerate(horizons):
        log('Превью '+s.name);fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained');lo=float(np.nanmin(before[i]));hi=float(np.nanmax(before[i]));stride=max(1,h.nx//1000);ext=[h.xmin/1000,h.xmax/1000,h.ymin/1000,h.ymax/1000]
        for ax,z,label in zip(axes,[before[i],after[i]],['Stage1','Stage2' if report['stage2'] else 'Stage1 (alignment off)']):
            im=ax.imshow(z[::stride,::stride],origin='lower',extent=ext,cmap='viridis',vmin=lo,vmax=hi);ax.set_title(s.name+' / '+label);ax.set_xlabel('X, km');ax.set_ylabel('Y, km')
            ax.scatter(s.xy[::12,0]/1000,s.xy[::12,1]/1000,c=s.z[::12],s=.15,cmap='viridis',vmin=lo,vmax=hi)
        fig.colorbar(im,ax=axes,label='VALUE');file='previews/'+s.name+'.png';fig.savefig(out/file,dpi=135);plt.close(fig)
        parts.append('<h2>'+html.escape(s.name)+'</h2><img style="max-width:100%" src="'+html.escape(file,quote=True)+'">')
    parts.append('<p>Статус: '+html.escape(report['status'])+'. См. quality_report.json и project.json. Исходные точки сохранены в source_points.</p>');(out/'index.html').write_text('\n'.join(parts),encoding='utf-8')
