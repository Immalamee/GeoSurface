"""Converged global field of corrections, retaining the input's fine structure.

Boundary normal slopes are fitted simultaneously without nearest sectors.
No compact support ending at an arbitrary distance from the known polygon.
"""
import time,gc
import numpy as np
from scipy.sparse import diags
import pyamg
from .elliptic_extension import EllipticExtension
from .boundary_correction import project_ranges
from .local_stack_alignment import fixed_anchor_infeasibility,interval_metrics,totals
from .seam_guard import stack_metrics

def repair_global_candidate(surfaces,pairs,log=print):
 start=time.perf_counter();h=surfaces[0].header
 original=np.stack([a.values for a in surfaces]);fixed=np.stack([a.known_mask for a in surfaces])
 if not np.isfinite(original).all():raise ValueError('В прогнозе есть пропуски')
 for a in surfaces:
  if a.known_values is None or not a.known_mask.any():raise ValueError('Нет известных якорей')
  if not np.array_equal(a.values[a.known_mask],a.known_values[a.known_mask]):raise ValueError('Изменены известные значения')
 if fixed_anchor_infeasibility(list(original),surfaces,pairs):raise ValueError('Несовместимые известные якоря')
 before=totals(interval_metrics(list(original),surfaces,pairs));seam=stack_metrics(list(original),surfaces,pairs)
 if seam['passed'] and not (before['crossings'] or before['floor_violations'] or before['extreme_thickness']):
  return list(original),dict(applied=False,linear_solver_verified=True,method='global_correction_then_topology_projection')
 cell=min(h.dx,h.dy)
 # A domain-sized decay extrapolated noisy two-point boundary slopes for
 # kilometres and generated large corrections. Infer their persistence from
 # measured slope/curvature, with a domain-based fallback for true planes.
 fallback=max(8*cell,min(h.xmax-h.xmin,h.ymax-h.ymin)/14.)
 scales=[]
 for row in seam['maps']:
  slope=row.get('measured_slope_p95',0.);curve=row.get('measured_curvature_p95',0.)
  if slope>0 and curve>slope*np.finfo('f').eps/cell:
   scales.append(slope/curve)
 length_m=max(8*cell,min(fallback,float(np.median(scales)) if scales else fallback));length=length_m/cell
 out=original.copy();solvers=[];groups={}
 for i,a in enumerate(surfaces):groups.setdefault(np.packbits(a.known_mask).tobytes(),[]).append(i)
 if not seam['passed']:
  for ids in groups.values():
   known=surfaces[ids[0]].known_mask;free=~known
   if not free.any():continue
   system=EllipticExtension(known,h.dx,h.dy,screening=length**-2);diag=np.zeros(free.sum());boundary=[];yf,xf=np.nonzero(free)
   for indices,points,w in system.edges:
    yn,xn=points;dy=yn-yf[indices];dx=xn-xf[indices];yp=yn+dy;xp=xn+dx
    use=(yp>=0)&(yp<h.ny)&(xp>=0)&(xp<h.nx);use[use]&=known[yp[use],xp[use]]
    ri=indices[use];diag[ri]+=16384*w[use];boundary.append((ri,(yn[use],xn[use]),(yp[use],xp[use]),16384*w[use]))
   matrix=system.matrix+diags(diag);del system;solver=pyamg.ruge_stuben_solver(matrix,max_coarse=200)
   for i in ids:
    log(f'Глобальное поле поправки {i+1}/{len(surfaces)}: {free.sum():,} ячеек');z=original[i];rhs=np.zeros(free.sum());zf=z[free]
    for ri,near,previous,w in boundary:rhs[ri]+=w*(2*z[near]-z[previous]-zf[ri])
    hist=[];delta=solver.solve(rhs,tol=1e-8,maxiter=100,accel='cg',residuals=hist);res=float(np.linalg.norm(matrix@delta-rhs)/max(1.,np.linalg.norm(rhs)))
    solvers.append(dict(surface=surfaces[i].title,relative_residual=res,iterations=max(len(hist)-1,0),converged=res<=1.01e-8))
    if not solvers[-1]['converged']:raise ValueError('Не сошёлся расчёт поля поправки')
    out[i][free]=(zf+delta).astype('f')
   del solver,matrix;gc.collect()
 # Elevation min/max of the measured footprint are not physical forecast
 # bounds. Such a box clips a valid outward slope back into an artificial
 # contour. Physical pair bounds and the independent correction budget apply.
 ranges=[(-np.inf,np.inf) for _ in surfaces];bounds=[(a.floor,a.ceiling) for a in pairs]
 for k in range(2):
  if k:
   bounds=[]
   for a in pairs:
    u,l=a.upper_index,a.lower_index;eps=8*np.finfo('f').eps*np.maximum(np.maximum(np.abs(out[u]),np.abs(out[l])),1.);loose=~(fixed[u]|fixed[l]);bounds.append((np.where(loose,a.floor+eps,a.floor),np.where(loose,a.ceiling-eps,a.ceiling)))
  out=project_ranges(out.astype('d'),(~fixed).astype('d'),pairs,bounds,ranges,sweeps=160).astype('f')
 for i,a in enumerate(surfaces):out[i][a.known_mask]=a.known_values[a.known_mask]
 return list(out),dict(method='global_correction_then_topology_projection',applied=any(not np.array_equal(a,b) for a,b in zip(original,out)),
  linear_solver_verified=all(a['converged'] for a in solvers),linear_systems=solvers,length_m=length_m,
  metrics=totals(interval_metrics(list(out),surfaces,pairs)),elapsed_seconds=time.perf_counter()-start,
  final_geometry_must_be_accepted_by_independent_guard=True)
