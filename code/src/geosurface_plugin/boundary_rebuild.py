"""Fast re-splicing of an existing Stage 1, without re-fitting transforms."""
from __future__ import annotations
import argparse
import copy
import json
import shutil
import time
from pathlib import Path
import numpy as np
from .boundary_transition import transition_stack, seam_metrics
from .grid_data import GridHeader, read_grd, resample_grid, write_grd
from .stage1_ray_guard import assess_stage1_rays


def rebuild_boundary(input_dir, output_dir, log=print):
    started=time.perf_counter()
    root=Path(input_dir).resolve();dest=Path(output_dir).resolve()
    if root==dest or dest in root.parents:
        raise ValueError('Выберите отдельную новую папку результата')
    if (dest/'quality_report.json').exists():
        raise ValueError('В папке уже есть результат. Выберите новую пустую папку')
    report=json.loads((root/'quality_report.json').read_text(encoding='utf-8-sig'))
    header=GridHeader.from_dict(report['target_grid'])
    sources=[];values=[]
    def resolve(p):
        p=Path(p);return p if p.is_absolute() else root/p
    for row in report['surfaces']:
        log('Чтение: '+row['title'])
        h,z=read_grd(resolve(row['completed_map']));values.append(resample_grid(h,z,header))
        h,z=read_grd(resolve(row['source']));sources.append(resample_grid(h,z,header))
    work=GridHeader.from_dict(report.get('effective_prediction_grid',report['target_grid']))
    width=8*max(abs(work.dx),abs(work.dy),abs(header.dx),abs(header.dy))
    log(f'Продолжение уклонов и косинусный переход шириной {width:.0f} м')
    width_diagnostics={}
    result=transition_stack(values,sources,(header.dx,header.dy),width,diagnostics=width_diagnostics)
    width=width_diagnostics['width_m']
    before=seam_metrics(values,sources,(header.dx,header.dy));after=seam_metrics(result,sources,(header.dx,header.dy))
    from .surface_alignment import AlignmentSurface,AlignmentSettings,_build_pair_models,_pair_counts,_robust_scale
    rows=[AlignmentSurface(row['surface_id'],row['title'],header,resolve(row['completed_map']),None,
            resolve(row['source']),z,None,s,np.isfinite(s),None,_robust_scale(s),float(np.nanmedian(s)))
            for row,z,s in zip(report['surfaces'],result,sources)]
    pairs=_build_pair_models(rows,AlignmentSettings(),report)
    relations=[dict(active=p.active,upper_index=p.upper_index,lower_index=p.lower_index,
                    upper=p.upper_title,lower=p.lower_title,gap_floor=p.floor,gap_ceiling=p.ceiling,
                    positive_fraction=p.positive_fraction,median_gap=p.median) for p in pairs]
    counts=[_pair_counts(result[p.upper_index],result[p.lower_index],p,
              rows[p.upper_index].known_mask,rows[p.lower_index].known_mask) for p in pairs]
    rays=assess_stage1_rays(result,[np.isfinite(s) for s in sources],relations,(header.dx,header.dy))
    known_changed=sum(int(np.count_nonzero(z[np.isfinite(s)]!=s[np.isfinite(s)])) for z,s in zip(result,sources))
    crossings=sum(int(np.count_nonzero((result[i+1]<result[i])&~(np.isfinite(sources[i])&np.isfinite(sources[i+1])))) for i in range(len(result)-1))
    seam_passed=all(a['excess_fraction']<=.01 and a['jump_p95_per_m']<=max(b['jump_p95_per_m']*1.10,a['interior_p95_per_m']*3) for a,b in zip(after,before))
    ready=bool(seam_passed and rays['passed'] and known_changed==0 and crossings==0)
    updated=copy.deepcopy(report)
    from . import ENGINE_BUILD
    updated.update(engine_build=ENGINE_BUILD,output_dir=str(dest),method='stage1_measured_local_linear_bilateral_cosine_resplice',
        stage1_boundary_ray_guard=rays,known_changed=known_changed,
        spatial_acceptance={'ready_for_stage_2':ready,'reason':'BOUNDARY_TRANSITION_CHECKS_PASSED' if ready else 'BLOCKED_BOUNDARY_TRANSITION_CHECKS','requires_visual_review':True},
        boundary_transition={'width_m':width,'seam_before':before,'seam_after':after,'seam_passed':seam_passed,
            'adaptive_width':width_diagnostics,
            'crossings_after':crossings,'known_changed':known_changed,'input_dir':str(root),
            'validation_scope':'boundary_geometry_only; forecast_accuracy_not_revalidated',
            'previous_cv_metrics_apply_to_input_forecast_only':True})
    updated['stratigraphy']={'relations':relations,'crossings_after':crossings}
    updated['interval_constraint_counts']=counts
    updated['elapsed_seconds']=time.perf_counter()-started
    # Do not attach the original CV numbers to the newly modified surfaces.
    updated['input_forecast_validation']=copy.deepcopy(report.get('joint_stack_model',{}))
    updated.setdefault('joint_stack_model',{})['metrics_are_measured']=False
    updated['joint_stack_model']['validation_method']='input_forecast_validation_only_boundary_resplice_not_crossvalidated'
    updated['validation_method']='boundary_geometry_only_not_forecast_accuracy'
    dest.mkdir(parents=True,exist_ok=True)
    for i,(row,z,s) in enumerate(zip(updated['surfaces'],result,sources)):
        row['input_forecast_validation']=row.pop('validation',None)
        row['quality']='Геометрия перехода проверена отдельно. Точность изменённого прогноза требует проверки.'
        row['completed_map']=f'maps/{i+1:02d}_{row["surface_id"]}_completed.grd'
        row['source']=f'source/{i+1:02d}_{row["surface_id"]}_source.grd'
        row['uncertainty_map']=None
        write_grd(dest/row['completed_map'],header,z);write_grd(dest/row['source'],header,s)
        h,v=read_grd(dest/row['completed_map'])
        if h!=header or not np.array_equal(v,z):raise RuntimeError('GRD не прошла обратное чтение')
        log(f'Сохранено {i+1}/{len(result)}: {row["title"]}')
    updated['boundary_transition']['export_readback_passed']=True
    updated['elapsed_seconds']=time.perf_counter()-started
    updated['report_html']=str(dest/'index.html')
    (dest/'quality_report.json').write_text(json.dumps(updated,ensure_ascii=False,indent=2),encoding='utf-8')
    (dest/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Stage 1: плавное сопряжение</h1><p>'+
        ('Проверки границы пройдены' if ready else 'Проверки границы не пройдены')+
        '</p><p>Точность изменённого прогноза отдельно не измерена. Числа исходной CV сохранены только как сведения о входе.</p><p>Подробности: quality_report.json. Карты: maps.</p>',encoding='utf-8')
    return updated


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input');parser.add_argument('--output');parser.add_argument('--align',action='store_true')
    args=parser.parse_args()
    if not args.input:
        import tkinter as tk
        from tkinter import filedialog,messagebox
        root=tk.Tk();root.withdraw()
        inp=filedialog.askdirectory(title='Результат Stage 1: папка с quality_report.json')
        if not inp:return
        out=filedialog.askdirectory(title='Папка для нового результата')
        if not out:return
        args.input=inp;args.output=str(Path(out)/time.strftime('Boundary_v19_%Y%m%d_%H%M%S'))
        args.align=True
    if not args.output:parser.error('Нужен --output')
    report=rebuild_boundary(args.input,args.output)
    print('Stage 1:',report['spatial_acceptance']['reason'])
    if args.align and report['spatial_acceptance']['ready_for_stage_2']:
        from .surface_alignment import run_alignment
        final=run_alignment(args.output,Path(args.output)/'Stage2')
        print('Stage 2:',final['alignment']['closure_gate']['status'])
    elif args.align:
        print('Stage 2 не запущен: переход не прошёл проверки. См. quality_report.json')


if __name__=='__main__':main()
