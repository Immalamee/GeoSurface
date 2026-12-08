"""Shared native-grid model of center and bounded interval thicknesses.

No XY routing, nearest-boundary identity, output-grid decimation, or final Z
filter. Prediction validation is separate from the geometric acceptance gate.
"""
import gc
import numpy as np
from scipy.special import logit, expit
from sklearn.ensemble import ExtraTreesRegressor
from .elliptic_extension import EllipticExtension
from .measurement_continuation import continue_measurements


def rebuild_native_stack(surfaces, pairs, features, log=print):
    n=len(surfaces)
    if len(pairs)!=n-1 or not all(p.active for p in pairs):
        raise ValueError('Ordered active relations are required for the full stack')
    h=surfaces[0].header
    if not features or any(f.shape!=h.shape for f in features):
        raise ValueError('Predictors must use the native surface grid')
    observed=np.stack([a.known_values for a in surfaces])
    valid=np.logical_and.reduce([a.known_mask for a in surfaces]);gaps=[]
    for p in pairs:
        g=observed[p.lower_index].astype('d')-observed[p.upper_index]
        valid&=(g>=p.floor)&(g<=p.ceiling);gaps.append(g)
    if valid.sum()<32:raise ValueError('Not enough common feasible measured columns')
    rng=np.random.default_rng(20261012)
    ids=rng.choice(np.flatnonzero(valid),min(120000,int(valid.sum())),replace=False)
    x=np.column_stack([f.ravel()[ids] for f in features]);mu=x.mean(axis=0);sd=np.maximum(x.std(axis=0),1e-6)
    x=(8*np.tanh((x-mu)/sd/8)).astype('f')
    channels=[np.mean(observed.astype('d'),axis=0)]
    channels += [logit(np.clip((g-p.floor)/(p.ceiling-p.floor),1e-6,1-1e-6)) for g,p in zip(gaps,pairs)]
    y=np.column_stack([v.ravel()[ids] for v in channels]);ym=y.mean(axis=0);ys=np.maximum(y.std(axis=0),1e-6)
    model=ExtraTreesRegressor(n_estimators=96,max_depth=24,min_samples_leaf=16,max_features=.7,n_jobs=4,random_state=142)
    log('Training shared native stack');model.fit(x,((y-ym)/ys).astype('f'));del x,y;gc.collect()
    latent=np.empty((n,h.cell_count),'f')
    for first in range(0,h.cell_count,40000):
        chunk=slice(first,min(first+40000,h.cell_count));xx=np.column_stack([f.ravel()[chunk] for f in features]);xx=(8*np.tanh((xx-mu)/sd/8)).astype('f')
        latent[:,chunk]=(model.predict(xx)*ys+ym).T
        if first%400000==0:log('Native prediction '+str(first)+'/'+str(h.cell_count))
    latent=latent.reshape(n,*h.shape);del model;gc.collect()
    system=EllipticExtension(valid,h.dx,h.dy);reports=[]
    for j,channel in enumerate(channels):
        latent[j],d=system.solve(channel,latent[j]);reports.append(d)
        if not d['converged']:raise ValueError('Latent continuation did not converge')
    del system,channels;gc.collect()
    g=np.stack([p.floor+(p.ceiling-p.floor)*expit(latent[j+1].astype('d')) for j,p in enumerate(pairs)])
    offsets=np.concatenate([np.zeros((1,*h.shape)),np.cumsum(g,axis=0)],axis=0)
    z=(latent[0]+offsets-offsets.mean(axis=0)).astype('f');del latent,g,offsets;gc.collect()
    for i,s in enumerate(surfaces):
        z[i,s.known_mask]=s.known_values[s.known_mask]
        z[i],d=continue_measurements(z[i],s.known_values,h.dx,h.dy);reports.append(d)
        log('Measurement interface '+str(i+1)+'/'+str(n));gc.collect()
    return z,dict(method='native_shared_bounded_stack_with_global_source_slope_continuation',linear_systems=reports,training_columns=len(ids),prediction_accuracy_independent_validation=False)
