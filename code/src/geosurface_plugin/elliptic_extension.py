"""Global Dirichlet residual continuation, without sector routing."""
import numpy as np
from scipy.sparse import coo_matrix
import pyamg

class EllipticExtension:
    def __init__(self, known, dx=1., dy=1., screening=None, weights=None, stencil=None):
        self.known=np.asarray(known,bool);self.free=~self.known
        self.screening=screening
        if not self.known.any():raise ValueError('Нет якорей для гармонического продолжения')
        y,x=np.nonzero(self.free);n=len(y);shape=known.shape
        idx=np.full(shape,-1,dtype=np.int32);idx[self.free]=np.arange(n)
        rows=[];cols=[];data=[];diag=np.zeros(n);self.edges=[];cell=min(dx,dy)
        edges=stencil if stencil is not None else [(1,0,(cell/dy)**2),(-1,0,(cell/dy)**2),(0,1,(cell/dx)**2),(0,-1,(cell/dx)**2)]
        for oy,ox,base_w in edges:
            if base_w<=0:raise ValueError('Вес пространственной связи должен быть положительным')
            valid=(y+oy>=0)&(y+oy<shape[0])&(x+ox>=0)&(x+ox<shape[1]);ri=np.flatnonzero(valid)
            yn,xn=y[valid]+oy,x[valid]+ox;ci=idx[yn,xn];free=ci>=0
            w=np.full(len(ri),base_w)
            if weights is not None:
                wx,wy=weights
                w*=wx[y[valid],np.minimum(x[valid],xn)] if ox else wy[np.minimum(y[valid],yn),x[valid]]
            diag[ri]+=w;rows.append(ri[free]);cols.append(ci[free]);data.append(-w[free])
            self.edges.append((ri[~free],(yn[~free],xn[~free]),w[~free]))
        if n:
            if screening is not None:
                self.alpha=np.broadcast_to(screening,shape)[self.free];diag+=self.alpha
            rows.append(np.arange(n));cols.append(np.arange(n));data.append(diag)
            self.matrix=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsr()
            self.solver=pyamg.ruge_stuben_solver(self.matrix,max_coarse=200)
        else:self.matrix=None
    def solve(self, observed, prediction=None, tolerance=1e-8):
        # When prediction is supplied, continue its measured residual rather
        # than replacing the geophysical forecast by a harmonic surface.
        z=np.asarray(observed,dtype='d');pred=np.zeros(z.shape) if prediction is None else np.asarray(prediction,dtype='d')
        if z.shape!=self.known.shape or pred.shape!=z.shape:raise ValueError('Несовпадение размеров поля')
        if not np.isfinite(z[self.known]).all() or not np.isfinite(pred).all():raise ValueError('Неполные данные продолжения')
        out=pred.copy();out[self.known]=z[self.known]
        if self.matrix is None:return out.astype('f'),dict(iterations=0,relative_residual=0.,max_residual=0.,converged=True)
        residual=z[self.known] if self.screening is not None else z[self.known]-pred[self.known]
        field=np.zeros(z.shape);field[self.known]=residual
        rhs=np.zeros(int(self.free.sum()))
        for ids,points,w in self.edges:rhs[ids]+=w*field[points]
        if self.screening is not None:rhs+=self.alpha*pred[self.free]
        history=[];sol=self.solver.solve(rhs,tol=tolerance,maxiter=100,accel='cg',residuals=history)
        error=self.matrix@sol-rhs;maximum=float(np.abs(error).max())
        norm=float(np.linalg.norm(error));reference=max(float(np.linalg.norm(rhs)),1.)
        converged=norm<=tolerance*reference*1.01
        out[self.free]=sol if self.screening is not None else pred[self.free]+sol
        return out.astype('f'),dict(iterations=max(len(history)-1,0),relative_residual=norm/reference,max_residual=maximum,converged=bool(converged))
