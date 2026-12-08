"""Boundary-guided correction field, with a joint constrained stack solve.

The geological prediction itself is not blurred. Only its correction has an
XY gradient penalty. Measured two-point slopes guide known/free grid edges;
all contributing edges are solved simultaneously, without nearest sectors.
ADMM combines this quadratic spatial model with Dykstra projection onto
interval constraints and the conservative input elevation range.
"""
from __future__ import annotations
import hashlib,time
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import splu
from .local_stack_alignment import storage_tolerance,interval_metrics,totals,fixed_anchor_infeasibility


class SpatialSystem:
    def __init__(self,free,known,distance,width,length,dx,dy,rho):
        self.free=free;shape=free.shape;y,x=np.nonzero(free);n=len(y)
        indices=np.full(shape,-1,dtype=np.int32);indices[free]=np.arange(n)
        rows=[];cols=[];values=[];diagonal=np.zeros(n);self.boundary=[]
        cell=min(dx,dy)
        for oy,ox,w in [(1,0,(cell/dy)**2),(-1,0,(cell/dy)**2),(0,1,(cell/dx)**2),(0,-1,(cell/dx)**2)]:
            inside=(y+oy>=0)&(y+oy<shape[0])&(x+ox>=0)&(x+ox<shape[1]);ri=np.flatnonzero(inside)
            yn,xn=y[inside]+oy,x[inside]+ox;diagonal[inside]+=w
            ci=indices[yn,xn];use=ci>=0
            rows.append(ri[use]);cols.append(ci[use]);values.append(np.full(use.sum(),-w))
            yp,xp=yn+oy,xn+ox
            safe=(yp>=0)&(yp<shape[0])&(xp>=0)&(xp<shape[1])
            valid=safe.copy();valid[safe]&=known[yp[safe],xp[safe]];valid&=known[yn,xn]
            if valid.any():
                ids=ri[valid];self.boundary.append((ids,(yn[valid],xn[valid]),(yp[valid],xp[valid]),16384*w))
                diagonal[ids]+=16384*w
        handover=.5*(1-np.cos(np.pi*np.clip(distance[free]/width,0,1)))
        self.alpha=length**-2*(.25+.75*handover)
        rows.append(np.arange(n));cols.append(np.arange(n));values.append(diagonal+self.alpha+rho)
        matrix=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsc()
        self.matrix=matrix
        self.factor=splu(matrix)

    def forcing(self,original):
        rhs=np.zeros(self.free.sum());p=original[self.free]
        for ids,near,previous,weight in self.boundary:
            rhs[ids]+=weight*(2*original[near]-original[previous]-p[ids])
        return rhs


def project_ranges(values,mobility,pairs,bounds,ranges,sweeps=400):
    active=np.zeros(values.shape[1:],bool)
    for p,(lo,hi) in zip(pairs,bounds):
        if not p.active:continue
        u,l=p.upper_index,p.lower_index;gap=values[l]-values[u]
        active|=((gap<lo)|(gap>hi))&((mobility[u]+mobility[l])>0)
    for i,(lo,hi) in enumerate(ranges):active|=((values[i]<lo)|(values[i]>hi))&(mobility[i]>0)
    if not active.any():return values.copy()
    z=values[:,active].copy();m=mobility[:,active];pair_dual=[np.zeros(z.shape[1]) for _ in pairs];box_dual=np.zeros_like(z)
    local_bounds=[tuple(float(b) if np.ndim(b)==0 else np.broadcast_to(b,active.shape)[active] for b in bound) for bound in bounds]
    for iteration in range(sweeps):
        old=z.copy()
        for j,(p,(lo,hi)) in enumerate(zip(pairs,local_bounds)):
            if not p.active:continue
            u,l=p.upper_index,p.lower_index;mu,ml=m[u],m[l];den=mu+ml
            yu=z[u]+mu*pair_dual[j];yl=z[l]-ml*pair_dual[j];gap=yl-yu
            d=np.divide(np.clip(gap,lo,hi)-gap,den,out=np.zeros_like(gap),where=den>0)
            z[u]=yu-mu*d;z[l]=yl+ml*d;pair_dual[j]=d
        y=z+box_dual
        for i,(lo,hi) in enumerate(ranges):z[i]=np.where(m[i]>0,np.clip(y[i],lo,hi),values[i][active])
        box_dual=y-z;box_dual[m==0]=0
        if np.max(np.abs(z-old))<1e-9:break
    out=values.copy();out[:,active]=z;return out


def repair_stack(surfaces,pairs,width_cells=64.,length_cells=8.,iterations=160,rho=.1,log=print,checkpoint=None):
    start=time.perf_counter();h=surfaces[0].header;dx,dy=abs(h.dx),abs(h.dy);cell=min(dx,dy)
    if not np.isfinite([dx,dy,width_cells,length_cells,rho]).all() or min(dx,dy,width_cells,length_cells,rho)<=0:
        raise ValueError('Недопустимый шаг сетки или параметры сопряжения')
    original=np.stack([s.values for s in surfaces]).astype('d');fixed=np.stack([s.known_mask for s in surfaces])
    if not np.isfinite(original).all():raise ValueError('В прогнозных картах есть пропуски')
    for s in surfaces:
        if s.known_values is None or not s.known_mask.any():raise ValueError('Нет исходных известный значений: '+s.title)
        if not np.array_equal(s.values[s.known_mask],s.known_values[s.known_mask]):raise ValueError('Stage 1 изменил измерения: '+s.title)
    if fixed_anchor_infeasibility(list(original),surfaces,pairs):raise ValueError('Несовместимые известные якоря')
    from .seam_guard import stack_metrics
    fix_boundary=not stack_metrics(list(original),surfaces,pairs)['passed']
    bad=np.zeros(original.shape[1:],bool)
    for p in pairs:
        u,l=p.upper_index,p.lower_index;g=original[l]-original[u];tol=storage_tolerance(original[u],original[l],p.median)
        bad|=((g<p.floor-tol)|(g>p.ceiling+tol))&~(fixed[u]&fixed[l])
    support=distance_transform_edt(~bad,sampling=(dy/cell,dx/cell))<12 if bad.any() else bad
    systems=[];forcing=[];free=[];cache={}
    for i,s in enumerate(surfaces):
        distance=distance_transform_edt(~s.known_mask,sampling=(dy/cell,dx/cell))
        f=(~s.known_mask)&(((distance<width_cells)&fix_boundary)|support);free.append(f)
        if not f.any():systems.append(None);forcing.append(None);continue
        key=hashlib.sha256(np.packbits(f).tobytes()+np.packbits(s.known_mask).tobytes()).hexdigest()
        if key not in cache:
            log(f'Матрица поля поправки {i+1}/{len(surfaces)}: {int(f.sum()):,} ячеек')
            cache[key]=SpatialSystem(f,s.known_mask,distance,width_cells,length_cells,dx,dy,rho)
        systems.append(cache[key]);forcing.append(cache[key].forcing(original[i]))
    free=np.stack(free);mobility=free.astype('d')
    if not free.any():
        return [s.values.copy() for s in surfaces],dict(method='joint_boundary_guided_correction',
            width_cells=width_cells,width_m=width_cells*cell,length_cells=length_cells,rho=rho,
            iterations=0,converged=True,primal_max=0.,step_max=0.,elapsed_seconds=time.perf_counter()-start,
            free_values=0,history=[],conservative_elevation_ranges=[],metrics=totals(interval_metrics(list(original),surfaces,pairs)))
    bounds=[]
    for p in pairs:
        margin=min((p.ceiling-p.floor)*.001,4*np.finfo('f').eps*max(float(np.max(np.abs(original))),1.))
        bounds.append((p.floor+margin,p.ceiling-margin))
    # Exact fixed spans may lie on real bounds; the numerical cushion must
    # not turn a feasible measured span into an impossible constraint.
    for u in range(len(surfaces)-2):
        interior=np.zeros(original.shape[1:],bool)
        for l in range(u+2,len(surfaces)):
            interior|=~free[l-1];ends=(~free[u])&(~free[l])&~interior;span=original[l]-original[u]
            low=sum(bounds[j][0] for j in range(u,l));high=sum(bounds[j][1] for j in range(u,l))
            tight=ends&((span<low)|(span>high))
            if tight.any():
                for j in range(u,l):a,b=bounds[j];bounds[j]=(np.where(tight,pairs[j].floor,a),np.where(tight,pairs[j].ceiling,b))
    ranges=[(float(z.min()),float(z.max())) for z in original]
    z=original.copy();dual=np.zeros_like(z);history=[];converged=False
    for iteration in range(iterations):
        x=original.copy()
        for system in set(s for s in systems if s is not None):
            ids=[i for i,s in enumerate(systems) if s is system]
            rhs=np.column_stack([forcing[i]+rho*(z[i]-dual[i]-original[i])[system.free] for i in ids])
            solved=system.factor.solve(rhs)
            for j,i in enumerate(ids):x[i][system.free]=original[i][system.free]+solved[:,j]
        previous=z;relaxed=1.6*x-.6*previous
        trial=relaxed+dual;trial[~free]=original[~free]
        z=project_ranges(trial,mobility,pairs,bounds,ranges)
        primal=float(np.max(np.abs(x-z)[free])) if free.any() else 0.
        movement=float(np.max(np.abs(z-previous)[free])) if free.any() else 0.
        dual+=relaxed-z;dual[~free]=0
        if iteration%10==0 or iteration==iterations-1:
            row=dict(iteration=iteration+1,primal_max=primal,step_max=movement);history.append(row)
            log(f'Поправка {iteration+1}/{iterations}: невязка {primal:.4g} м; шаг {movement:.4g} м')
            if checkpoint:checkpoint(z.astype('f'),row)
        if primal<.01 and movement<.01:converged=True;break
    out=[z[i].astype('f') for i in range(len(surfaces))]
    for i,s in enumerate(surfaces):out[i][s.known_mask]=s.known_values[s.known_mask]
    diag=dict(method='joint_boundary_guided_correction',width_cells=width_cells,width_m=width_cells*cell,
        length_cells=length_cells,rho=rho,iterations=iteration+1,converged=converged,primal_max=primal,step_max=movement,
        elapsed_seconds=time.perf_counter()-start,free_values=int(free.sum()),history=history,
        conservative_elevation_ranges=ranges,metrics=totals(interval_metrics(out,surfaces,pairs)))
    return out,diag


def repair_boundary_candidate(surfaces,pairs,width_cells=64.,length_cells=8.,log=print):
    """One spatial correction solve, followed by exact topology projection.

    This is the explicit sequential construction requested for the guard;
    it does not claim to be the minimizer of a joint spatial/vertical QP.
    Acceptance examines the actual projected fields, never the preprojection.
    """
    from .seam_guard import stack_metrics
    started=time.perf_counter();h=surfaces[0].header;dx,dy=h.dx,h.dy;cell=min(dx,dy)
    if not np.isfinite([dx,dy,width_cells,length_cells]).all() or min(dx,dy,width_cells,length_cells)<=0:raise ValueError('Недопустимые размеры сетки')
    original=np.stack([s.values for s in surfaces]).astype('d');fixed=np.stack([s.known_mask for s in surfaces])
    for s in surfaces:
        if s.known_values is None or not s.known_mask.any():raise ValueError('Нет измеренных якорей')
        if not np.array_equal(s.values[s.known_mask],s.known_values[s.known_mask]):raise ValueError('Stage 1 изменил известные значения')
    if not np.isfinite(original).all():raise ValueError('Неполные прогнозные карты')
    if fixed_anchor_infeasibility(list(original),surfaces,pairs):raise ValueError('Несовместимые фиксированные якоря')
    baseline=totals(interval_metrics(list(original),surfaces,pairs));seam=stack_metrics(list(original),surfaces,pairs)
    if seam['passed'] and baseline['crossings']==0 and baseline['floor_violations']==0 and baseline['extreme_thickness']==0:
        return [s.values.copy() for s in surfaces],dict(method='sequential_spatial_correction_topology_projection',linear_solver_verified=True,applied=False,elapsed_seconds=time.perf_counter()-started)
    z=original.copy();cache={};solvers=[]
    if not seam['passed']:
        for i,s in enumerate(surfaces):
            distance=distance_transform_edt(~s.known_mask,sampling=(dy/cell,dx/cell));free=(~s.known_mask)&(distance<width_cells)
            if not free.any():continue
            key=hashlib.sha256(np.packbits(free).tobytes()+np.packbits(s.known_mask).tobytes()).hexdigest()
            if key not in cache:
                log(f'Сопряжение: матрица {i+1}/{len(surfaces)}, {free.sum():,} прогнозных значений')
                cache[key]=SpatialSystem(free,s.known_mask,distance,width_cells,length_cells,dx,dy,0.)
            system=cache[key];rhs=system.forcing(original[i]);delta=system.factor.solve(rhs)
            # Verify the direct linear solve against its unscaled equations.
            # SuperLU permutes rows/columns; the original CSC matrix is kept
            # explicitly below, so verification is independent of permutations.
            error=system.matrix@delta-rhs
            relative=float(np.linalg.norm(error)/max(np.linalg.norm(rhs),1.))
            solvers.append(dict(surface=s.title,relative_residual=relative,converged=relative<1e-9));z[i][free]+=delta
    del cache
    mobility=(~fixed).astype('d');ranges=[(float(a.min()),float(a.max())) for a in original]
    bounds=[(p.floor,p.ceiling) for p in pairs]
    z=project_ranges(z,mobility,pairs,bounds,ranges,sweeps=1000).astype('f')
    # Interior float32 cushion; anchored spans retain exact physical bounds.
    for _ in range(3):
        safe=[]
        for p in pairs:
            u,l=p.upper_index,p.lower_index;eps=8*np.finfo('f').eps*np.maximum(np.maximum(np.abs(z[u]),np.abs(z[l])),1.)
            loose=~(fixed[u]|fixed[l]);safe.append((np.where(loose,p.floor+eps,p.floor),np.where(loose,p.ceiling-eps,p.ceiling)))
        z=project_ranges(z.astype('d'),mobility,pairs,safe,ranges,sweeps=1000).astype('f')
    for i,s in enumerate(surfaces):z[i][s.known_mask]=s.known_values[s.known_mask]
    return list(z),dict(method='sequential_spatial_correction_topology_projection',linear_solver_verified=all(d['converged'] for d in solvers),
        linear_systems=solvers,width_m=width_cells*cell,length_m=length_cells*cell,
        elapsed_seconds=time.perf_counter()-started,applied=any(not np.array_equal(a,b) for a,b in zip(z,original)),
        metrics=totals(interval_metrics(list(z),surfaces,pairs)))
