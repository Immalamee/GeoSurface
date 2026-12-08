"""Detect loss of existing fine structure outside local repair defects.

No normalization by the candidate's own range: flattening a prediction
cannot make its loss of structure disappear from this comparison.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter, binary_dilation, binary_erosion


def texture_retention(before, after, mutable, defect=None):
    before=np.asarray(before,dtype=np.float32)
    after=np.asarray(after,dtype=np.float32)
    mutable=np.asarray(mutable,dtype=bool)
    if before.shape != after.shape or mutable.shape != before.shape:
        raise ValueError('Размеры карт контроля детализации различаются')
    support=mutable & np.isfinite(before) & np.isfinite(after)
    # Filter halos and a Dirichlet interface are not independent texture
    # samples. Their discontinuities have a separate absolute seam check.
    # Largest Gaussian kernel extends 4*5 cells; RMS extends four more.
    support=binary_erosion(support,iterations=24,border_value=0)
    if defect is not None:
        # Genuine invalid input cells may have to lose their old structure.
        # This exclusion is fixed from BEFORE, never from the candidate.
        support &= ~binary_dilation(np.asarray(defect,bool),iterations=24)
    yy,xx=np.indices(before.shape,dtype=np.float32)
    xx/=max(before.shape[1]-1,1);yy/=max(before.shape[0]-1,1)
    sample=np.isfinite(before)&np.isfinite(after)
    ids=np.flatnonzero(sample)[::max(int(sample.sum())//20000,1)]
    design=np.column_stack([np.ones(len(ids)),xx.ravel()[ids],yy.ravel()[ids]])
    fields=[]
    for z in (before,after):
        coef=np.linalg.lstsq(design,z.ravel()[ids],rcond=None)[0]
        fields.append(z-(coef[0]+coef[1]*xx+coef[2]*yy))
    rows=[]
    for sigma in (2.,5.):
        b=fields[0]-gaussian_filter(fields[0],sigma,mode='reflect')
        a=fields[1]-gaussian_filter(fields[1],sigma,mode='reflect')
        eb=uniform_filter(b*b,9,mode='reflect')
        ea=uniform_filter(a*a,9,mode='reflect')
        amplitude=float(np.max(np.abs(before))) if before.size else 0.
        scale=float(np.percentile(before[np.isfinite(before)],95)-np.percentile(before[np.isfinite(before)],5))
        # A perfectly planar map has no fine structure. Its reflected filter
        # halo and roundoff must not be interpreted as geological texture.
        floor=max((amplitude*np.finfo(np.float32).eps*32)**2,(scale*.001)**2,1e-18)
        if support.any():floor=max(floor,float(np.percentile(eb[support],25)))
        active=support & (eb>floor)
        ratio=np.sqrt(np.maximum(ea,0)/np.maximum(eb,floor))
        loss=active & (ratio<.8)
        rows.append(dict(scale_cells=sigma,evaluated_cells=int(active.sum()),
                         median_amplitude_ratio=float(np.median(ratio[active])) if active.any() else 1.,
                         lost_structure_fraction=float(loss.sum()/max(int(active.sum()),1))))
    return dict(passed=all(r['lost_structure_fraction']<=.01 for r in rows),scales=rows,
                amplitude_retention_limit=.8,maximum_loss_fraction=.01,signal_floor_fraction=.001,
                scope='existing_texture_outside_preexisting_local_interval_defects')
