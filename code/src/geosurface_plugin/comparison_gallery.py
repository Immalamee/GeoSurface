"""Exact-grid side-by-side figures; plotting never modifies a GRD array."""
from pathlib import Path
from html import escape
import json
import os
import tempfile
import numpy as np


def short_title(value):
    return str(value).replace('поверхности_результат_18062026_','')


def save_comparison(path, title, before, after, header, *, window=None, difference=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    if window is None:window=(slice(0,before.shape[0]),slice(0,before.shape[1]))
    sy,sx=window;b=before[window];a=after[window]
    extent=(header.xmin+(sx.start-.5)*header.dx,header.xmin+(sx.stop-.5)*header.dx,
            header.ymin+(sy.start-.5)*header.dy,header.ymin+(sy.stop-.5)*header.dy)
    finite=np.concatenate([b[np.isfinite(b)],a[np.isfinite(a)]])
    lo,hi=(float(finite.min()),float(finite.max())) if finite.size else (0.,1.)
    if hi<=lo:hi=lo+1.
    width=max(14.,2*b.shape[1]/190+1.8);height=max(5.2,b.shape[0]/190+1.4)
    fig,axes=plt.subplots(1,2,figsize=(width,height),dpi=200,layout='constrained',sharex=True,sharey=True)
    d=a.astype('d')-b
    if difference:
        lim=max(float(np.max(np.abs(d))),1e-6)
        axes[0].imshow(np.where(d!=0,1.,0.),origin='lower',extent=extent,cmap='Greys',vmin=0,vmax=1,
                       interpolation='nearest',aspect='equal')
        axes[0].set_title('Изменённые ячейки',fontsize=15)
        im=axes[1].imshow(d,origin='lower',extent=extent,cmap='coolwarm',vmin=-lim,vmax=lim,
                         interpolation='nearest',aspect='equal')
        axes[1].set_title('Поправка Stage 2 − Stage 1',fontsize=15)
        fig.colorbar(im,ax=axes[1],shrink=.8,label='Поправка, м')
    else:
        for ax,arr,label in zip(axes,[b,a],['После Stage 1','После Stage 2']):
            im=ax.imshow(arr,origin='lower',extent=extent,cmap='viridis',vmin=lo,vmax=hi,
                         interpolation='nearest',aspect='equal')
            ax.set_title(label,fontsize=15)
        fig.colorbar(im,ax=axes,shrink=.8,label='Значение, м · общая шкала')
    for ax in axes:
        ax.set_xlabel('X, м');ax.set_ylabel('Y, м')
        ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False));ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.ticklabel_format(style='plain',useOffset=False);ax.tick_params(labelsize=9)
    fig.suptitle(title,fontsize=18)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.render-',suffix='.tmp',delete=False) as handle:
        temporary=Path(handle.name)
    try:
        fig.savefig(temporary,dpi=200,format='png')
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
        plt.close(fig)
    return dict(vmin=lo,vmax=hi,shape=list(b.shape),interpolation='nearest',origin='lower',extent=list(extent),
                changed_cells=int(np.count_nonzero(d)),max_correction=float(np.max(np.abs(d))))


def local_window(delta, radius=96):
    iy,ix=np.unravel_index(np.argmax(np.abs(delta)),delta.shape)
    return (slice(max(int(iy)-radius,0),min(int(iy)+radius+1,delta.shape[0])),
            slice(max(int(ix)-radius,0),min(int(ix)+radius+1,delta.shape[1])))


def build_gallery(run_dir, surfaces, before, after, report):
    root=Path(run_dir);folder=root/'comparisons';folder.mkdir(exist_ok=True)
    figures=[];cards=[]
    def add(name,title,b,a,h,subtitle):
        png=folder/(name+'.png');meta=save_comparison(png,title,b,a,h)
        figures.append(dict(name=name,title=title,path='comparisons/'+png.name,**meta))
        links=[f'<a href="comparisons/{escape(png.name)}">Полный размер</a>']
        d=a.astype('d')-b
        if np.any(d):
            crop=local_window(d)
            zoom=folder/(name+'_zoom.png');save_comparison(zoom,title+' · зона максимальной поправки',b,a,h,window=crop)
            correction=folder/(name+'_correction.png');save_comparison(correction,title,b,a,h,difference=True)
            links.extend([f'<a href="comparisons/{escape(zoom.name)}">Увеличение изменений</a>',
                          f'<a href="comparisons/{escape(correction.name)}">Поле поправки</a>'])
        cards.append(f'<section><h2>{escape(title)}</h2><p>{escape(subtitle)}</p><p>{" · ".join(links)}</p>'
            f'<a href="comparisons/{escape(png.name)}"><img loading="lazy" src="comparisons/{escape(png.name)}"></a></section>')
    by_id={s.surface_id:i for i,s in enumerate(surfaces)}
    for i,(s,b,a,row) in enumerate(zip(surfaces,before,after,report['surfaces']),1):
        add(f'surface_{i:02d}',short_title(s.title),b,a,s.header,
            f"Изменено ячеек: {row['changed_cells']:,}. Максимальная поправка: {row['max_correction']:.6g} м. Известных изменено: {row['known_cells_changed']}.")
    for i,row in enumerate(report['intervals'],1):
        u,l=by_id[row['upper_id']],by_id[row['lower_id']]
        b=before[l].astype('d')-before[u];a=after[l].astype('d')-after[u]
        add(f'thickness_{i:02d}',f"Мощность {short_title(row['upper'])} → {short_title(row['lower'])}",b,a,surfaces[u].header,
            f"Ниже минимума: {row['floor_violations_before']:,} → {row['floor_violations_after']:,}. Выше максимума: {row['extreme_before']:,} → {row['extreme_after']:,}.")
    status=report['final_status'];accepted=report['alignment']['closure_gate']['passed']
    message='Результат принят по проверкам Stage 2.' if accepted else 'Увязка заблокирована. Справа сохранён исходный Stage 1; причины — в отчёте.'
    page=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Stage 1 / Stage 2 — сравнение</title>
    <style>body{{font:17px Segoe UI,Arial;margin:30px auto;padding:0 24px;max-width:1600px;color:#172637;background:#fff}}h1{{font-size:32px}}h2{{font-size:24px}}section{{margin:32px 0;padding-top:18px;border-top:1px solid #ddd}}img{{width:100%;height:auto}}a{{color:#145cb1}}.status{{padding:18px;background:{'#edf5ef' if accepted else '#fff0e8'}}}</style>
    <h1>После Stage 1 — слева · после Stage 2 — справа</h1><p class="status">{escape(status)}. {escape(message)}</p>
    <p>Сравнение одних и тех же ячеек: общие координаты, одинаковые пределы цвета, полный диапазон значений, без сглаживания картинки.
    При открытии PNG в полном размере можно рассмотреть исходный шаг сетки. Поле поправки показано отдельно.</p>
    <p><a href="index.html">Численный отчёт и проверки</a> · <a href="maps_aligned/">Итоговые GRD</a></p>
    {''.join(cards)}</html>'''
    (root/'comparisons.html').write_text(page,encoding='utf-8')
    (root/'comparison_manifest.json').write_text(json.dumps(figures,ensure_ascii=False,indent=2),encoding='utf-8')
    return 'comparisons.html'
