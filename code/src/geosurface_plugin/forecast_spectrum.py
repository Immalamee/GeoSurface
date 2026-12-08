"""Match only excess fine-scale forecast energy to measured spatial detail.

One shared convex Gaussian mixture is used across the complete stack. It is
constant over XY, so it cannot create sector switches or a new outer repair
ring. Measured cells are restored exactly. This is forecast regularisation,
not validation of geological prediction accuracy.
"""
import numpy as np
from scipy.ndimage import gaussian_filter,distance_transform_edt

def match_forecast_resolution(surfaces,log=print):
    h=surfaces[0].header;cell=min(abs(h.dx),abs(h.dy));levels=(1.,2.,4.,8.,16.)
    energies=[];masks=[]
    for s in surfaces:
        dk=distance_transform_edt(s.known_mask,sampling=(h.dy/cell,h.dx/cell))
        df=distance_transform_edt(~s.known_mask,sampling=(h.dy/cell,h.dx/cell))
        k=dk>32;f=df>32;masks.append((k,f))
        if min(k.sum(),f.sum())<64:energies.append(None);continue
        a=s.values.astype('d');old=a;row=[]
        ks=max(float(np.percentile(a[k],95)-np.percentile(a[k],5)),1e-6)
        fs=max(float(np.percentile(a[f],95)-np.percentile(a[f],5)),1e-6)
        for level in levels:
            smooth=gaussian_filter(a,(level*cell/h.dy,level*cell/h.dx),mode='nearest')
            detail=old-smooth
            ek=float(np.sqrt(np.mean(detail[k]**2)))/ks
            ef=float(np.sqrt(np.mean(detail[f]**2)))/fs
            row.append(dict(scale_cells=level,measured_energy=ek,forecast_energy=ef,ratio=ef/max(ek,1e-12)))
            old=smooth
        energies.append(row)
    available=[r for r in energies if r is not None]
    if not available:return [s.values.copy() for s in surfaces],dict(applied=False,reason='insufficient interior support',gains=[1.]*len(levels))
    ratio=np.median([[r['ratio'] for r in row] for row in available],axis=0)
    # A 50% buffer tolerates normal regional changes. Monotone gains make
    # every Gaussian coefficient nonnegative and prevent new extrema.
    gains=np.maximum.accumulate(np.minimum(1.,1.5/np.maximum(ratio,1e-12)))
    out=[]
    for s in surfaces:
        a=s.values.astype('d');result=gains[0]*a
        for j,level in enumerate(levels):
            next_gain=gains[j+1] if j+1<len(gains) else 1.
            coefficient=next_gain-gains[j]
            if coefficient>0:result+=coefficient*gaussian_filter(a,(level*cell/h.dy,level*cell/h.dx),mode='nearest')
        z=result.astype('f');z[s.known_mask]=s.known_values[s.known_mask];out.append(z)
    report=dict(applied=bool(np.any(gains<1)),levels_cells=list(levels),median_energy_ratio=ratio.tolist(),
                gains=gains.tolist(),per_surface=[dict(surface=s.title,energies=e) for s,e in zip(surfaces,energies)],
                known_changed=0,scope='forecast_detail_only_not_prediction_accuracy')
    log('Спектр прогноза: отношения '+str(ratio.round(2).tolist())+'; сохранённая доля деталей '+str(gains.round(3).tolist()))
    return out,report
