"""Continuous potential-field model plus global residual calibration.

No tree splits, nearest-boundary experts, or sector switches. A single feature
map is fitted to both end horizons and log gap proportions. The same spatial
holdout mask removes every horizon. Validation never sees completed maps.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.linalg import cho_factor,cho_solve
from .elliptic_extension import EllipticExtension

@dataclass
class ContinuousSettings:
    model_kind:str='rff'
    seed:int=1729
    max_training_rows:int=70000
    components:int=384
    pca_components:int=32
    smoothing_cells:float=.8
    ridge_candidates:tuple=(.3,3.,30.)

def resize(a,shape):
    y,x=np.meshgrid(np.linspace(0,a.shape[0]-1,shape[0]),np.linspace(0,a.shape[1]-1,shape[1]),indexing='ij')
    return map_coordinates(a,[y,x],order=1,mode='nearest').astype('f')

def encode(sources,known):
    z=np.stack(sources);span=z[-1]-z[0];gaps=np.diff(z,axis=0)
    valid=known&np.isfinite(z).all(axis=0)&(gaps>0).all(axis=0)
    channels=np.zeros((len(sources)+1,*known.shape),dtype='f')
    channels[0][valid]=z[0][valid];channels[1][valid]=z[-1][valid]
    for j,g in enumerate(gaps):channels[j+2][valid]=np.log(np.maximum(g[valid]/span[valid],1e-8))
    return channels,valid

def decode(parameters):
    top,bottom=parameters[:2];logits=parameters[2:].astype('d');logits-=logits.max(axis=0)
    weights=np.exp(logits);weights/=weights.sum(axis=0);span=bottom.astype('d')-top
    if np.any(span<=0):raise ValueError('Новый геофизический прогноз крайних горизонтов пересекается')
    out=[top.copy()];c=np.zeros(top.shape)
    for w in weights[:-1]:c+=w;out.append((top+span*c).astype('f'))
    out.append(bottom.copy());return out

def validation_metrics(truth,pred,mask):
    a=truth[mask].astype('d');b=pred[mask].astype('d');e=b-a
    return dict(n=int(mask.sum()),mae=float(np.abs(e).mean()),p80=float(np.percentile(np.abs(e),80)),
        p95=float(np.percentile(np.abs(e),95)),bias=float(e.mean()),r2=float(1-np.sum(e*e)/max(np.sum((a-a.mean())**2),1e-12)))

class ContinuousModel:
    def __init__(self,features,train,settings):
        if features.ndim!=3 or features.shape[1:]!=train.shape:raise ValueError('Размеры трансформант не совпадают')
        rng=np.random.default_rng(settings.seed);ids=np.flatnonzero(train)
        if len(ids)<64:raise ValueError('Недостаточно общей измеренной области')
        sample=rng.choice(ids,min(len(ids),settings.max_training_rows),replace=False)
        columns=[];normalisation=[]
        for raw in features:
            a=gaussian_filter(np.asarray(raw,'f'),settings.smoothing_cells,mode='nearest');v=a.ravel()[sample]
            center=float(np.median(v));scale=max(float(np.percentile(v,95)-np.percentile(v,5)),1e-8)
            columns.append((3*np.tanh((a-center)/(3*scale))).ravel());normalisation.append((center,scale))
        self.physical=np.column_stack(columns).astype('f');del columns
        v=self.physical[sample].astype('d');self.mean=v.mean(axis=0);centered=v-self.mean
        cov=centered.T@centered/max(len(v)-1,1);eig,vec=np.linalg.eigh(cov);order=np.argsort(eig)[::-1]
        if eig.max()<=1e-12:raise ValueError('Трансформанты не содержат изменчивых признаков')
        components=min(settings.pca_components,int(np.sum(eig>eig.max()*1e-6)))
        self.pca=vec[:,order[:components]].astype('f');projected=(self.physical-self.mean.astype('f'))@self.pca
        self.pca_retained_variance=float(np.sum(eig[order[:components]])/np.sum(eig))
        typical=float(np.median(np.sum(projected[sample]**2,axis=1)))
        self.frequencies=rng.normal(size=(components,settings.components)).astype('f')*np.sqrt(2/max(typical,1e-6))
        self.phase=rng.uniform(0,2*np.pi,settings.components).astype('f')
        yy,xx=np.mgrid[-1:1:complex(train.shape[0]),-1:1:complex(train.shape[1])]
        coordinates=np.column_stack([np.ones(xx.size),xx.ravel(),yy.ravel(),(xx*xx).ravel(),(xx*yy).ravel(),(yy*yy).ravel()]).astype('f')
        self.design=np.concatenate([coordinates,projected,np.sqrt(2/settings.components)*np.cos(projected@self.frequencies+self.phase)],axis=1).astype('f')
        self.train_ids=sample;self.normalisation=normalisation;self.settings=settings
    def fit_predict(self,targets,alpha):
        y=targets.reshape(targets.shape[0],-1).T[self.train_ids].astype('d');center=y.mean(axis=0);scale=np.maximum(y.std(axis=0),.001)
        x=self.design[self.train_ids].astype('d');cov=x.T@x;penalty=np.full(cov.shape[0],alpha);penalty[0]=0
        cov.flat[::len(cov)+1]+=penalty
        coef=cho_solve(cho_factor(cov),(x.T@((y-center)/scale)))
        pred=np.empty((self.design.shape[0],y.shape[1]),dtype='f')
        for start in range(0,len(pred),50000):pred[start:start+50000]=(self.design[start:start+50000]@coef*scale+center).astype('f')
        return pred.T.reshape(targets.shape),dict(ridge_alpha=float(alpha),training_rows=len(x),basis_columns=x.shape[1],pca_retained_variance=self.pca_retained_variance)

class JointForestModel:
    """Shared leaf weights average complete ordered measured stacks.

    Only physical predictors enter the trees; XY coordinates cannot produce
    coordinate-aligned splits. One positive Gaussian operator smooths the
    raw predictions before global native-grid boundary calibration.
    """
    def __init__(self,features,train,settings):
        self.settings=settings;self.shape=train.shape
        rng=np.random.default_rng(settings.seed);ids=np.flatnonzero(train)
        self.train_ids=rng.choice(ids,min(len(ids),settings.max_training_rows),replace=False)
        self.design=np.column_stack([gaussian_filter(np.asarray(a,'f'),settings.smoothing_cells,mode='nearest').ravel() for a in features])
        if not np.isfinite(self.design).all():raise ValueError('Неполные трансформанты')
    def fit_predict(self,targets,leaf):
        from sklearn.ensemble import ExtraTreesRegressor
        encoded=targets.reshape(targets.shape[0],-1)[:,self.train_ids];truth=np.stack(decode(encoded)).T.astype('d')
        centers=truth.mean(axis=0);scales=np.maximum(truth.std(axis=0),.001)
        model=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=int(leaf),max_depth=24,max_features=.8,n_jobs=4,random_state=self.settings.seed)
        model.fit(self.design[self.train_ids],(truth-centers)/scales)
        pred=(model.predict(self.design)*scales+centers).T.reshape((truth.shape[1],*self.shape)).astype('f')
        pred=np.stack([gaussian_filter(a,1.2,mode='nearest') for a in pred])
        parameters,valid=encode(list(pred),np.ones(self.shape,bool))
        if not valid.all():raise ValueError('Нарушение порядка в совместном прогнозе')
        return parameters,dict(model='shared_ordered_stack_forest_then_positive_gaussian',minimum_leaf_samples=int(leaf),trees=64,training_rows=len(truth),coordinate_features=False)

def calibrate(params,observed,train,dx,dy,system=None):
    system=system or EllipticExtension(train,dx,dy);out=[];reports=[]
    for a,p in zip(observed,params):
        v,d=system.solve(a,p);out.append(v);reports.append(d)
    return np.stack(out),reports

def fit_validate_predict(sources,features,dx,dy,settings=None,log=print):
    settings=settings or ContinuousSettings();known=np.logical_and.reduce([np.isfinite(a) for a in sources]);encoded,valid=encode(sources,known)
    factory=JointForestModel if settings.model_kind=='joint_forest' else ContinuousModel
    yy,xx=np.indices(known.shape);rows=[];scores={a:[] for a in settings.ridge_candidates}
    scales=[max(float(np.percentile(a[valid],95)-np.percentile(a[valid],5)),1.) for a in sources]
    for name,direction in [('west',-xx),('east',xx),('south',-yy),('north',yy)]:
        test=valid&(direction>=np.quantile(direction[valid],.8));train=valid&~test
        log('Независимая проверка всей пачки: '+name);model=factory(features,train,settings);system=EllipticExtension(train,dx,dy)
        for alpha in settings.ridge_candidates:
            raw,diag=model.fit_predict(encoded,alpha);cal,solvers=calibrate(raw,encoded,train,dx,dy,system)
            if not all(d['converged'] for d in solvers):raise ValueError('Не сошлось продолжение в CV')
            try:pred=decode(cal)
            except ValueError:
                scores[alpha].append(1e9);rows.append(dict(fold=name,alpha=alpha,rejected='end_horizon_crossing'));continue
            metrics=[validation_metrics(a,b,test) for a,b in zip(sources,pred)]
            score=float(np.mean([(a['p80']+.25*a['p95'])/s for a,s in zip(metrics,scales)]));scores[alpha].append(score)
            rows.append(dict(fold=name,alpha=alpha,score=score,metrics=metrics,solver=solvers))
            log(f'  alpha={alpha:g}; score={score:.4f}')
        del model,system
    selected=min(scores,key=lambda a:np.mean(scores[a]))
    if np.mean(scores[selected])>=1e8:raise ValueError('Все модели прогнозируют пересечение крайних горизонтов')
    log('Выбран единый прогноз: параметр='+str(selected));model=factory(features,valid,settings);raw,diag=model.fit_predict(encoded,selected)
    return raw,dict(selected_alpha=selected,candidate_scores={str(a):float(np.mean(v)) for a,v in scores.items()},validation=rows,
        model_kind=settings.model_kind,parameter_meaning='minimum_leaf_samples' if settings.model_kind=='joint_forest' else 'ridge_alpha',
        validation_method='all_horizons_held_out_together_external_20_percent_strips',fit=diag,
        known_conflict_cells=int(np.count_nonzero(known&~valid)),prediction_accuracy_not_certified_outside_measured_area=True)
