"""C1 expert coefficients. Surface arrays are never convolved here."""
import numpy as np
from scipy.ndimage import distance_transform_edt

def cosine_transition(value,center,width):
 if width<=0:raise ValueError('Переход должен иметь положительную ширину')
 t=np.clip((np.asarray(value)-center+width)/(2*width),0.,1.)
 return .5*(1.-np.cos(np.pi*t))

def distance_weights(distance,q50,q80):
 q50=max(float(q50),1.);q80=max(float(q80),q50+1.)
 width=max(2.,.25*(q80-q50),.15*q50)
 a=cosine_transition(distance,q50,width);b=cosine_transition(distance,q80,width)
 out=[1-a,a*(1-b),b];total=sum(out)
 return {k:(v/np.maximum(total,1e-12)).astype('f') for k,v in zip(('near','middle','far'),out)}

def distance_levels(distance,q50,q80,values):
 w=distance_weights(distance,q50,q80)
 return sum(v*w[k] for k,v in zip(('near','middle','far'),values)).astype('f')

def sector_weights(known,convention="axial"):
 y,x=np.indices(known.shape,dtype='f');yk,xk=np.nonzero(known)
 if not len(yk):raise ValueError('Нет известной области')
 cy=float(np.median(yk) if convention=="quadrant" else yk.mean());cx=float(np.median(xk) if convention=="quadrant" else xk.mean());radius=np.hypot(x-cx,y-cy)
 # A positive angular partition; no nearest-anchor identity or sector edges.
 angle=np.arctan2(y-cy,x-cx);concentration=2.*np.clip(radius/max(min(known.shape)*.15,1),0,1)
 # _sector_map's centres are east, north, west, south (not diagonals).
 offset=np.pi/4 if convention=="quadrant" else 0.
 if convention not in ("axial","quadrant"):raise ValueError("Неизвестная нумерация секторов")
 raw=np.stack([np.exp(concentration*np.cos(angle-j*np.pi/2-offset)) for j in range(4)])
 raw/=raw.sum(axis=0)
 return raw.astype('f')


def sampled_partition(distance,known,indices,sectoral=False):
 d=np.asarray(distance);outside=d[~known]
 q50,q80=np.percentile(outside,[50,80]) if outside.size else (1.,2.)
 zone=distance_weights(d,q50,q80)
 zw=np.column_stack([zone[k].ravel()[indices] for k in ('near','middle','far')])
 if not sectoral:return zw
 angular=sector_weights(known,convention='quadrant').reshape(4,-1)[:,indices].T
 return angular[:,:,None]*zw[:,None,:]

def blend_sector_residuals(candidates,base,known,distance,plans,indices):
 indices=np.asarray(indices);base=np.asarray(base,dtype='f')
 if base.shape!=(len(indices),):raise ValueError('Размер базового кандидата не совпадает')
 for a in candidates.values():
  if np.asarray(a).shape!=base.shape:raise ValueError('Размер кандидата не совпадает')
 partition=sampled_partition(distance,known,indices,sectoral=True)
 out=np.zeros_like(base)
 for sector in range(4):
  for j,name in enumerate(('near','middle','far')):
   row=plans.get(str(sector),{}).get(name,{})
   total=sum(max(0.,float(v)) for v in row.values())
   if total<=1e-12:continue
   local=np.zeros_like(base)
   for candidate,weight in row.items():
    if candidate=='no_change' or candidate not in candidates:continue
    local+=np.float32(max(0.,float(weight))/total)*(candidates[candidate]-base)
   out+=partition[:,sector,j]*local
 return out

def mix_absolute_residuals(predictions,base,champion,weights,scale):
 # Include the zero-residual no_change expert in the normalization. Otherwise
 # a 5% accepted correction would be amplified to a 100% model replacement.
 total=sum(max(0.,float(w)) for w in weights.values())
 out=np.zeros_like(champion,dtype='f')
 if total<=1e-12:return out
 for name,weight in weights.items():
  if name=='no_change' or name not in predictions:continue
  out+=np.float32(max(0.,float(weight))/total)*(base+np.float32(scale)*predictions[name]-champion)
 return out
