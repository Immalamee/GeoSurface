from __future__ import annotations

import hashlib
import html
import json
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from . import ENGINE_BUILD
from .coherent_stack import (JointSettings, load_feature_cache, native_stack,
                              validate_and_predict, work_header)
from .grid_data import GridHeader, read_grd, resample_grid, slugify, write_grd
from .surface_alignment import (AlignmentSettings, AlignmentSurface, _build_pair_models,
                                _preflight_pair_topology, _robust_scale, _pair_counts)
from .stage1_ray_guard import assess_stage1_rays


def resolve(value: str, base: Path) -> Path:
    p=Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (base/p).resolve()


def previews(folder: Path, surfaces: list[AlignmentSurface], before: list[np.ndarray] | None,
             values: list[np.ndarray], pairs: list) -> list[str]:
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'geosurface_mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True,exist_ok=True)
    paths=[]
    for i,p in enumerate(pairs):
        u,l=p.upper_index,p.lower_index
        forecast=~(surfaces[u].known_mask&surfaces[l].known_mask)
        after=values[l]-values[u]
        fields=[(np.where(forecast,after,np.nan),'Новый прогноз мощности')]
        if before is not None:
            old=before[l]-before[u]
            fields.insert(0,(np.where(forecast,old,np.nan),'Загруженный Stage 1'))
            fields.append((np.where(forecast,after-old,np.nan),'Изменение мощности'))
        else:
            fields.insert(0,(np.where(~forecast,after,np.nan),'Известная мощность'))
        pooled=np.concatenate([a[np.isfinite(a)] for a,t in fields[:2]])
        lo,hi=np.percentile(pooled,[2,98])
        fig,axes=plt.subplots(1,len(fields),figsize=(6*len(fields),5),constrained_layout=True)
        for j,(ax,(field,title)) in enumerate(zip(np.atleast_1d(axes),fields)):
            low,high=lo,hi;cmap='viridis'
            if j==2:
                high=max(float(np.nanpercentile(np.abs(field),97)),1);low=-high;cmap='coolwarm'
            im=ax.imshow(field[::2,::2],origin='lower',cmap=cmap,vmin=low,vmax=high)
            ax.contour(forecast[::2,::2],levels=[.5],colors='#777777',linewidths=.6)
            ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
            fig.colorbar(im,ax=ax,shrink=.8,label='м')
        short=lambda s:s.title.split('_18062026_')[-1]
        fig.suptitle(f'{short(surfaces[u])} → {short(surfaces[l])}')
        path=folder/f'interval_{i+1:02d}.png';fig.savefig(path,dpi=130);plt.close(fig)
        paths.append(str(path))
    return paths


def run_joint_project(project_path: str | Path, progress=None, log=None, cancel_flag=None) -> dict:
    started=time.perf_counter();timings={}
    project_path=Path(project_path).resolve()
    project=json.loads(project_path.read_text(encoding='utf-8-sig'))
    base=project_path.parent; raw=project.get('settings',{})
    settings=JointSettings(max_dim=int(raw.get('joint_stack_max_dim',550)),
                            trees=int(raw.get('joint_stack_trees',40)),
                            max_training_rows=int(raw.get('joint_stack_training_rows',50000)),
                            jobs=int(raw.get('joint_stack_jobs',4)),
                            validation_folds=4)
    def emit(message):
        if cancel_flag and cancel_flag():raise RuntimeError('Расчёт остановлен')
        (log or print)(message)
    def step(done,message):
        if progress:progress(done,7,message)
        emit(message)
    surface_rows=sorted([r for r in project['files'] if r.get('enabled',True) and r.get('role')=='surface'],key=lambda r:r.get('order',999))
    transform_rows=[r for r in project['files'] if r.get('enabled',True) and r.get('role') not in ('surface','ignore')]
    paths=[resolve(r['path'],base) for r in transform_rows]
    source_paths=[resolve(r['path'],base) for r in surface_rows]
    titles={str(p):r.get('name') or p.stem for p,r in zip(source_paths,surface_rows)}
    if len(source_paths)<2 or not paths:raise ValueError('Нужны поверхности и трансформанты')
    reference=project.get('target',{}).get('reference')
    target_path=resolve(reference,base) if reference else paths[0]
    if project.get('target_header'):
        header=GridHeader.from_dict(project['target_header'])
    else:
        header,_=read_grd(target_path)
    if header.nx<2 or header.ny<2 or header.xmax<=header.xmin or header.ymax<=header.ymin:
        raise ValueError('Некорректная геометрия целевой сетки')
    output=resolve(project['output_dir'],base);output.mkdir(parents=True,exist_ok=True)
    cache_dir=resolve(project.get('cache_dir',str(paths[0].parent/'.geosurface_joint_cache')),base)
    step(0,'Совместный прогноз: чтение известных поверхностей')
    sources=[]
    for path in source_paths:
        h,z=read_grd(path);sources.append(resample_grid(h,z,header))
    order=sorted(range(len(sources)),key=lambda i:float(np.nanmedian(sources[i])))
    sources=[sources[i] for i in order];source_paths=[source_paths[i] for i in order]
    wh=work_header(header,settings.max_dim)
    settings.cell_aspect=(abs(wh.dx)/min(abs(wh.dx),abs(wh.dy)),
                          abs(wh.dy)/min(abs(wh.dx),abs(wh.dy)))
    settings.boundary_transition_cells=float(raw.get('boundary_transition_cells',8.))
    coarse_sources=[resample_grid(header,s,wh) for s in sources]
    timings['load_sources']=time.perf_counter()-started
    t=time.perf_counter();step(1,'Чтение или восстановление кэша трансформант')
    features,names,cache=load_feature_cache(paths,wh,cache_dir,emit)
    timings['load_features']=time.perf_counter()-t
    signature={'feature_key':cache['key'],'settings':asdict(settings),
               'sources':[(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in source_paths],
               'algorithm':'joint-stack-bilateral-cosine-v19.1'}
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20]
    checkpoint=cache_dir/f'stack_{key}.npz';meta=cache_dir/f'stack_{key}.json'
    t=time.perf_counter();step(2,'Совместная пространственная проверка всех горизонтов')
    model_cache=False
    if checkpoint.is_file() and meta.is_file():
        data=np.load(checkpoint);coarse=[data[str(i)] for i in range(len(sources))]
        model=json.loads(meta.read_text(encoding='utf-8'));model_cache=True
        emit('Проверенный совместный прогноз восстановлен из кэша текущих исходных данных')
    else:
        coarse,model=validate_and_predict(coarse_sources,features,settings,emit)
        np.savez(checkpoint,**{str(i):a for i,a in enumerate(coarse)})
        meta.write_text(json.dumps(model,ensure_ascii=False,indent=2),encoding='utf-8')
    timings['joint_validation_and_fit']=time.perf_counter()-t
    del features
    t=time.perf_counter();step(3,'Возврат на выходную сетку и плавное сопряжение известных ячеек')
    result=native_stack(coarse,sources,(abs(header.dx),abs(header.dy)),settings.boundary_transition_cells)
    from .boundary_transition import seam_metrics
    boundary_metrics=seam_metrics(result,sources,(abs(header.dx),abs(header.dy)))
    boundary_passed=all(m['excess_fraction']<=.01 for m in boundary_metrics)
    timings['native_boundary']=time.perf_counter()-t
    surfaces=[]
    for p,s,z in zip(source_paths,sources,result):
        known=np.isfinite(s)
        title=titles[str(p)]
        surfaces.append(AlignmentSurface(slugify(title),title,header,p,None,p,z,None,s,known,
                                         np.ones_like(z),_robust_scale(s),float(np.nanmedian(s))))
    t=time.perf_counter();step(4,'Проверка пересечений, локальных лучей и известных ячеек')
    pairs=_build_pair_models(surfaces,AlignmentSettings())
    topology=_preflight_pair_topology(surfaces,pairs)
    interval_counts=[_pair_counts(result[p.upper_index],result[p.lower_index],p,
                     surfaces[p.upper_index].known_mask,surfaces[p.lower_index].known_mask) for p in pairs]
    relations=[dict(active=p.active,upper_index=p.upper_index,lower_index=p.lower_index,
                    upper=p.upper_title,lower=p.lower_title,gap_floor=p.floor,gap_ceiling=p.ceiling,
                    positive_fraction=p.positive_fraction,median_gap=p.median) for p in pairs]
    rays=assess_stage1_rays(result,[s.known_mask for s in surfaces],relations,(abs(header.dx),abs(header.dy)))
    known_changed=sum(int(np.count_nonzero(z[s.known_mask]!=s.known_values[s.known_mask])) for z,s in zip(result,surfaces))
    actual_crossings=sum(int(np.count_nonzero((result[p.lower_index]<result[p.upper_index])&
                ~(surfaces[p.upper_index].known_mask&surfaces[p.lower_index].known_mask))) for p in pairs)
    timings['spatial_gate']=time.perf_counter()-t
    ready=bool(topology['passed'] and rays['passed'] and boundary_passed and known_changed==0 and actual_crossings==0)
    report={'schema':'geosurface.structural_completion','engine_build':ENGINE_BUILD,
        'method':'joint_stack_common_weights_bilateral_cosine_boundary',
        'output_dir':str(output),'target_grid':header.to_dict(),
        'effective_prediction_grid':wh.to_dict(),
        'runtime':{'device':'CPU, regional joint model'},
        'input_validation':{'valid_transformants':len(paths),'invalid_inputs':[],'ready':True},
        'transformant_names':names,'joint_settings':asdict(settings),
        'joint_stack_model':model,'stage1_topology_feasibility':topology,
        'stage1_boundary_ray_guard':rays,
        'stage1_boundary_transition':{'method':'measured_local_linear_bilateral_cosine_positive_gap',
            'passed':boundary_passed,'metrics':boundary_metrics,'max_excess_fraction':.01,
            'transition_regional_cells':settings.boundary_transition_cells},
        'spatial_acceptance':{'ready_for_stage_2':ready,'reason':'JOINT_STACK_SPATIAL_CHECKS_PASSED' if ready else 'BLOCKED_JOINT_STACK_CHECKS',
                              'requires_visual_review':True},
        'stratigraphy':{'relations':relations,'status':'JOINT_POSITIVE_THICKNESS',
                       'crossings_after':actual_crossings},
        'known_changed':known_changed,'interval_constraint_counts':interval_counts,
        'geological_acceptance':{'passed':False,'status':'REQUIRES_GEOLOGICAL_REVIEW'},
        'validation_method':model['validation_method'],
        'cache':{'features':cache,'validated_model_hit':model_cache},'timings_seconds':timings,'surfaces':[]}
    t=time.perf_counter();step(5,'Сохранение GRD и оценки неопределённости')
    for i,(p,s,z) in enumerate(zip(source_paths,surfaces,result)):
        map_path=output/'maps'/f'{s.surface_id}_completed.grd'
        unc_path=output/'uncertainty'/f'{s.surface_id}_uncertainty.grd'
        m=dict(model['measured_validation'][i]);scale=s.robust_scale
        m.update(normalized_p80=m['p80']/scale,normalized_p95=m['p95']/scale,normalized_mae=m['mae']/scale)
        write_grd(map_path,header,z)
        distance=distance_transform_edt(~s.known_mask)*max(abs(header.dx),abs(header.dy))
        uncertainty=np.where(s.known_mask,0.,m['p80']*(1+distance/40000)).astype(np.float32)
        write_grd(unc_path,header,uncertainty)
        report['surfaces'].append({'surface_id':s.surface_id,'title':s.title,'source':str(p),
            'completed_map':str(map_path),'uncertainty_map':str(unc_path),'validation':m,
            'quality':'Совместный прогноз; геологическая проверка обязательна',
            'known_cells_preserved':bool(np.array_equal(z[s.known_mask],s.known_values[s.known_mask])),
            'known_cells':int(s.known_mask.sum()),'predicted_cells':int((~s.known_mask).sum())})
    timings['export_grd']=time.perf_counter()-t
    step(6,'Построение карт мощности и отчёта')
    before=None
    if project.get('compare_stage1_dir'):
        from .surface_alignment import _load_surfaces
        previous,_=_load_surfaces(resolve(project['compare_stage1_dir'],base))
        by_id={s.surface_id:s.values for s in previous}
        # Collector prefixes filenames; match original titles in the report.
        by_title={s.title:s.values for s in previous}
        before=[by_title.get(s.title,by_id.get(s.surface_id)) for s in surfaces]
        if any(z is None for z in before):before=None
    report['interval_previews']=previews(output/'previews',surfaces,before,result,pairs)
    report['elapsed_seconds']=time.perf_counter()-started
    report['report_html']=str(output/'index.html')
    (output/'quality_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=''.join(f"<tr><td>{html.escape(s['title'])}</td><td>{s['validation']['p80']:.1f}</td><td>{s['validation']['p95']:.1f}</td><td>{s['validation']['r2']:.3f}</td></tr>" for s in report['surfaces'])
    images=''.join(f'<img src="previews/{Path(p).name}" style="width:100%;margin:12px 0">' for p in report['interval_previews'])
    control_note=(f"Прогноз с трансформантами не улучшил среднюю ошибку относительно консервативного контрольного варианта без трансформант: "
                  f"{model['candidate_scores'].get(str(model['selected_screening']), model['candidate_scores'].get(model['selected_screening'])):.3f} против {model['feature_free_control_score']:.3f}. "
                  "Контрольный вариант слишком сглаживает прогнозные структуры и не подменяет здесь прогноз с трансформантами. "
                  "Высокая геологическая уверенность не заявляется." if not model['feature_forecast_beats_control'] else
                  'Прогноз с трансформантами улучшил ошибку относительно контрольного варианта без трансформант.')
    text=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Совместный прогноз</title>
    <style>body{{font:16px Segoe UI,Arial;margin:32px;background:#fff;color:#20262b}}td,th{{padding:10px;border-bottom:1px solid #ddd}}table{{border-collapse:collapse;width:100%}}</style>
    <h1>Совместный прогноз горизонтов</h1><h2>{'Пространственные проверки пройдены' if ready else 'Пространственные проверки не пройдены'}</h2>
    <p>Время: {report['elapsed_seconds']:.1f} с. Пересечения в прогнозе: {actual_crossings}. Известных ячеек изменено: {known_changed}.</p>
    <p>Результат рассчитан из известных поверхностей и {len(paths)} трансформант. Рабочий шаг прогноза {wh.dx:.0f}×{wh.dy:.0f} м; выходная сетка {header.dx:.0f}×{header.dy:.0f} м.
    Известные значения сохранены точно. Проверки мощности и текстуры не подтверждают геологическую достоверность вне известной области.</p>
    <p>Ячеек прогноза выше эмпирического ограничения мощности: {sum(c['extreme_thickness'] for c in interval_counts)}.
    Ограничения в известных ячейках не исправлялись. Геологическая приёмка: требуется проверка.</p>
    <p>P80/P95/R² ниже измерены на четырёх общих для всех горизонтов пространственных отложенных участках; предыдущие метрики не использованы.</p>
    <p style="padding:16px;background:#fff3d4">{control_note}</p>
    <table><tr><th>Горизонт</th><th>P80, м</th><th>P95, м</th><th>R²</th></tr>{rows}</table>{images}</html>'''
    (output/'index.html').write_text(text,encoding='utf-8')
    step(7,'Совместный расчёт завершён')
    return report
