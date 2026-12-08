"""Absolute interface diagnostics, including feasible no-op outputs."""
import numpy as np
from scipy.ndimage import label

def channel_metrics(z,source,dx,dy):
    if source is None:
        return dict(evaluated=False,passed=False,reason='Нет исходных известных значений')
    k=np.isfinite(source);z=np.asarray(z,dtype='d');jump=[];reference=[];curve=[];cref=[]
    # Isolated 1–4 sample anchors cannot establish a spatial continuation
    # slope. Preserve them as hard anchors, but assess seams on supported
    # footprints; report the omitted count explicitly.
    components,n=label(k);sizes=np.bincount(components.ravel());sizes[0]=0
    unsupported=k&(sizes[components]<16)
    k=k&~unsupported;excluded=int(unsupported.sum())
    for axis,step in [(0,dy),(1,dx)]:
        a,b=(k[:-1],k[1:]) if axis==0 else (k[:,:-1],k[:,1:]);d=np.abs(np.diff(z,axis=axis))/step
        jump.append(d[a!=b]);reference.append(d[a&b])
        a,b,c=(k[:-2],k[1:-1],k[2:]) if axis==0 else (k[:,:-2],k[:,1:-1],k[:,2:])
        d2=np.abs(np.diff(z,n=2,axis=axis))/step**2
        curve.append(d2[(a&b&~c)|(~a&b&c)]);cref.append(d2[a&b&c])
    j,r,c,cr=map(np.concatenate,[jump,reference,curve,cref])
    if not len(j) or not len(r):return dict(evaluated=False,passed=bool(k.all()),reason='Недостаточно данных границы',unsupported_anchor_cells=excluded)
    eps=float(max(float(np.max(np.abs(z)))*np.finfo('f').eps/min(dx,dy),1e-12))
    jp,rp,cp,rcp=[float(np.percentile(a,95)) if len(a) else 0. for a in [j,r,c,cr]]
    slope_ok=jp<=max(1.5*rp,8*eps);curvature_limit=max(2*rcp,.15*rp/min(dx,dy),8*eps/min(dx,dy))
    return dict(evaluated=True,passed=bool(slope_ok and cp<=curvature_limit),boundary_edges=len(j),unsupported_anchor_cells=excluded,
        jump_p95=jp,measured_slope_p95=rp,slope_ratio=jp/max(rp,eps),curvature_p95=cp,
        measured_curvature_p95=rcp,curvature_limit=curvature_limit,curvature_passed=bool(cp<=curvature_limit),slope_passed=bool(slope_ok))

def stack_metrics(values,surfaces,pairs):
    rows=[];h=surfaces[0].header
    for z,s in zip(values,surfaces):rows.append(dict(map=s.title,kind='surface',**channel_metrics(z,s.known_values,h.dx,h.dy)))
    for p in pairs:
        u,l=p.upper_index,p.lower_index
        rows.append(dict(map=p.upper_title+' → '+p.lower_title,kind='thickness',
            **channel_metrics(values[l].astype('d')-values[u],
                (surfaces[l].known_values.astype('d')-surfaces[u].known_values)
                if surfaces[l].known_values is not None and surfaces[u].known_values is not None else None,h.dx,h.dy)))
    return dict(passed=all(r['passed'] for r in rows),maps=rows,scope='native_grid_measurement_forecast_interfaces')
