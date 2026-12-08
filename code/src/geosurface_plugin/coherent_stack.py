"""Joint horizon model with shared nonnegative weights for the measured stacks.

All horizons share each spatial validation mask. Boundary residuals are extended
by a discrete elliptic solve, without nearest-boundary or sector routing.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from sklearn.ensemble import ExtraTreesRegressor

from .grid_data import GridHeader, read_grd, resample_grid, nearest_fill


@dataclass
class JointSettings:
    max_dim: int = 600
    trees: int = 48
    max_training_rows: int = 70000
    jobs: int = 4
    smoothing_cells: float = 1.2
    seed: int = 1729
    validation_folds: int = 4
    boundary_transition_cells: float = 8.
    cell_aspect: tuple[float, float] = (1., 1.)


def work_header(header: GridHeader, max_dim: int) -> GridHeader:
    ratio = min(1., max_dim / max(header.shape))
    return GridHeader(max(8, int(round(header.nx * ratio))),
                      max(8, int(round(header.ny * ratio))),
                      header.xmin, header.xmax, header.ymin, header.ymax)


def resize(array: np.ndarray, shape: tuple[int, int], order: int = 1) -> np.ndarray:
    y = np.linspace(0, array.shape[0]-1, shape[0], dtype=np.float32)
    x = np.linspace(0, array.shape[1]-1, shape[1], dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return map_coordinates(array, [yy, xx], order=order, mode="nearest").astype(np.float32)


def load_feature_cache(paths: list[Path], header: GridHeader, cache_dir: Path,
                       log: Callable[[str], None] = print) -> tuple[np.ndarray, list[str], dict]:
    # Stat signatures invalidate changed inputs; caching never substitutes a
    # previous forecast or previous validation report for the current inputs.
    signature = {"schema": "joint-features-v1", "header": header.to_dict(),
                 "files": [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = cache_dir / f"features_{key}.json"
    array_path = cache_dir / f"features_{key}.npy"
    if manifest.is_file() and array_path.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        values = np.load(array_path, mmap_mode="r")
        if values.shape == tuple(meta["shape"]):
            log(f"Кэш трансформант: {len(meta['names'])} карт, без повторного чтения GRD")
            return values, meta["names"], {"hit": True, "key": key}
    values = np.lib.format.open_memmap(array_path.with_suffix('.tmp.npy'), mode="w+",
                                       dtype=np.float32, shape=(len(paths), *header.shape))
    names = []
    for i, path in enumerate(paths):
        source_header, data = read_grd(path)
        sampled = resample_grid(source_header, data, header)
        if np.isfinite(sampled).mean() < .95:
            raise ValueError(f"Неполное покрытие трансформанты: {path.name}")
        values[i] = nearest_fill(sampled)
        names.append(path.stem)
        if i % 12 == 0 or i+1 == len(paths):
            log(f"Трансформанты {i+1}/{len(paths)}")
    values.flush()
    del values
    os.replace(array_path.with_suffix('.tmp.npy'), array_path)
    manifest.write_text(json.dumps({"shape": [len(paths), *header.shape], "names": names,
                                    "signature": signature}, ensure_ascii=False), encoding="utf-8")
    return np.load(array_path, mmap_mode="r"), names, {"hit": False, "key": key}


def feature_design(features: np.ndarray, train: np.ndarray) -> np.ndarray:
    # Smooth transform maps once at regional resolution, and use one global
    # feature map. There are no hard zone switches or nearest-sector experts.
    cols = []
    for f in features:
        a = gaussian_filter(np.asarray(f, np.float32), 1., mode="nearest")
        sample = a[train]
        center = float(np.median(sample))
        scale = max(float(np.percentile(sample, 95)-np.percentile(sample, 5)), 1e-6)
        cols.append(np.clip((a-center)/scale, -3., 3.).ravel())
    y, x = np.mgrid[-1:1:complex(train.shape[0]), -1:1:complex(train.shape[1])]
    cols.extend([x.ravel(), y.ravel(), (x*x).ravel(), (x*y).ravel(), (y*y).ravel()])
    return np.column_stack(cols).astype(np.float32)


def harmonic_residual(observed: np.ndarray, prediction: np.ndarray, train: np.ndarray,
                      dx: float = 1., dy: float = 1., screening: float | None = None) -> np.ndarray:
    """Solve all channels with one Laplacian and fixed measured values.

    With screening, solve full values towards the common model prediction.
    Without screening, solve residuals (legacy diagnostic mode).
    """
    if not train.any():
        raise ValueError("Нет известных ячеек для совместного прогноза")
    result = prediction.copy()
    if train.all():
        return observed.copy()
    residual = np.zeros_like(prediction, dtype=np.float64)
    residual[train] = observed[train]-prediction[train] if screening is None else observed[train]
    unknown = ~train
    indices = np.full(train.shape, -1, dtype=np.int32)
    indices[unknown] = np.arange(unknown.sum(), dtype=np.int32)
    rows, cols, vals = [], [], []
    rhs = np.zeros((int(unknown.sum()), prediction.shape[-1]), dtype=np.float64)
    diagonal = np.zeros(train.shape, dtype=np.float64)
    for step, weight in [((0,1), 1./dx**2), ((0,-1), 1./dx**2),
                         ((1,0), 1./dy**2), ((-1,0), 1./dy**2)]:
        yy, xx = np.nonzero(unknown)
        yn, xn = yy+step[0], xx+step[1]
        inside = (yn >= 0)&(yn < train.shape[0])&(xn >= 0)&(xn < train.shape[1])
        yy, xx, yn, xn = yy[inside], xx[inside], yn[inside], xn[inside]
        row_idx = indices[yy,xx]
        diagonal[yy,xx] += weight
        free = unknown[yn,xn]
        rows.extend(row_idx[free]); cols.extend(indices[yn[free],xn[free]])
        vals.extend(np.full(int(free.sum()), -weight))
        rhs[row_idx[~free]] += weight*residual[yn[~free],xn[~free]]
    if screening is not None:
        diagonal[unknown] += screening
        rhs += screening*prediction[unknown]
    rows.extend(indices[unknown]); cols.extend(indices[unknown]); vals.extend(diagonal[unknown])
    matrix = coo_matrix((vals,(rows,cols)), shape=(int(unknown.sum()),)*2).tocsc()
    solved = splu(matrix).solve(rhs)
    if screening is None: result[unknown] += solved.astype(np.float32)
    else: result[unknown] = solved.astype(np.float32)
    result[train] = observed[train]
    return result


def fit_predict(sources: list[np.ndarray], features: np.ndarray, train: np.ndarray,
                settings: JointSettings, mixes: tuple[float,...] = (0., .003, .03, .3)) -> dict[float,list[np.ndarray]]:
    channels = np.stack(sources,axis=-1)
    design = feature_design(features, train)
    ids = np.flatnonzero(train)
    rng = np.random.default_rng(settings.seed)
    if ids.size > settings.max_training_rows:
        ids = rng.choice(ids, settings.max_training_rows, replace=False)
    targets = channels.reshape(-1, channels.shape[-1])[ids]
    centers = np.median(targets, axis=0)
    scales = np.maximum(np.percentile(targets,95,axis=0)-np.percentile(targets,5,axis=0),.01)
    normalized = (targets-centers)/scales
    forest_pred = np.broadcast_to(centers,channels.shape).copy()
    if any(mix > 0 for mix in mixes):
        forest = ExtraTreesRegressor(n_estimators=settings.trees, max_depth=18,
                    min_samples_leaf=24, max_features=.6,
                    n_jobs=settings.jobs, random_state=settings.seed)
        forest.fit(design[ids],normalized)
        forest_pred = (forest.predict(design)*scales+centers).reshape(channels.shape).astype(np.float32)
    out = {}
    for mix in mixes:
        predicted = forest_pred.astype(np.float32).copy()
        for channel in range(predicted.shape[-1]):
            predicted[...,channel] = gaussian_filter(predicted[...,channel], settings.smoothing_cells, mode="nearest")
        # Shared tree leaf weights average whole measured stacks. The common
        # screened Laplacian is also a positive linear operator, so positive
        # measured gaps remain positive without a vertical clipping step.
        corrected = harmonic_residual(channels,predicted,train,screening=mix)
        from .boundary_transition import transition_stack
        masked = [np.where(train, s, np.nan) for s in sources]
        out[mix] = transition_stack([corrected[...,j] for j in range(channels.shape[-1])],
                    masked, settings.cell_aspect,
                    width=settings.boundary_transition_cells*max(settings.cell_aspect))
    return out


def metrics(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict:
    y,p = truth[mask].astype(np.float64),pred[mask].astype(np.float64)
    error = p-y
    variance = float(np.sum((y-y.mean())**2))
    return {"n": int(mask.sum()),"p80":float(np.percentile(np.abs(error),80)),
            "p95":float(np.percentile(np.abs(error),95)),"mae":float(np.mean(np.abs(error))),
            "bias":float(np.mean(error)),"r2":1-float(np.sum(error*error))/max(variance,1e-12)}


def common_folds(known: np.ndarray, count: int = 4) -> list[tuple[str,np.ndarray,np.ndarray]]:
    y,x = np.indices(known.shape)
    fields = [("west",-x),("east",x),("south",-y),("north",y)]
    folds = []
    for name,direction in fields[:count]:
        threshold = np.quantile(direction[known],.80)
        holdout = known & (direction >= threshold)
        train = known & ~holdout
        # Holdout is an external strip for every horizon simultaneously. The
        # original completed maps are never fed to this validation procedure.
        folds.append((name,train,holdout))
    return folds


def validate_and_predict(sources: list[np.ndarray], features: np.ndarray,
                         settings: JointSettings, log: Callable[[str],None] = print) -> tuple[list[np.ndarray],dict]:
    if len(sources)<2:raise ValueError('Для совместной пачки нужны минимум две поверхности')
    if any(s.shape!=sources[0].shape for s in sources) or features.ndim!=3 or features.shape[1:]!=sources[0].shape:
        raise ValueError('Размеры поверхностей и трансформант должны совпадать')
    known = np.logical_and.reduce([np.isfinite(s) for s in sources])
    # Measured conflicts are immutable and excluded from joint-stack training;
    # they are explicitly reported rather than silently converted to labels.
    ordered = np.logical_and.reduce([sources[i+1]>sources[i] for i in range(len(sources)-1)])
    train_known = known & ordered
    if int(train_known.sum())<64:
        raise ValueError('Недостаточно общей известной упорядоченной области: нужно минимум 64 рабочие ячейки')
    scales = [max(float(np.percentile(s[known],95)-np.percentile(s[known],5)),1.) for s in sources]
    validation = {mix:[] for mix in (0.,.003,.03,.3)}
    observations = [[] for _ in sources]
    predictions = {mix:[[] for _ in sources] for mix in validation}
    for i,(name,train,test) in enumerate(common_folds(train_known,settings.validation_folds)):
        if int(train.sum())<24 or int(test.sum())<8:
            raise ValueError('Известная область слишком узкая для пространственной проверки; увеличьте область исходных данных')
        log(f"Совместная проверка {i+1}/{settings.validation_folds}: {name}")
        predicted = fit_predict(sources,features,train,settings)
        for j,s in enumerate(sources): observations[j].append(s[test])
        for mix,values in predicted.items():
            for j,z in enumerate(values): predictions[mix][j].append(z[test])
            per_surface = [metrics(s,z,test) for s,z in zip(sources,values)]
            validation[mix].append({"fold":name,"surfaces":per_surface})
    scores = {mix:float(np.mean([m['p80']/scale+.25*m['p95']/scale
                    for f in folds for m,scale in zip(f['surfaces'],scales)]))
              for mix,folds in validation.items()}
    # Zero screening is a feature-free control, not the requested forecast
    # from potential-field transforms. Report its score explicitly, and select
    # only among models that actually use the transforms in the forecast.
    selected = min((mix for mix in scores if mix>0),key=scores.get)
    log(f"Выбран единый прогноз: screening={selected:g}; реальные CV scores {scores}")
    values = fit_predict(sources,features,train_known,settings,(selected,))[selected]
    measured = []
    for j in range(len(sources)):
        truth=np.concatenate(observations[j]); pred=np.concatenate(predictions[selected][j])
        measured.append(metrics(truth,pred,np.ones(truth.shape,bool)))
    return values,{"selected_screening":selected,"candidate_scores":scores,
                   "feature_free_control_score":scores[0.],
                   "feature_forecast_beats_control":bool(scores[selected]<scores[0.]),
                   "measured_validation":measured,
                   "validation":validation[selected],"all_validation":validation,
                   "known_conflict_cells":int(np.count_nonzero(known&~ordered)),
                   "validation_method":"all_horizons_masked_together_external_20_percent_strips",
                   "metrics_are_measured":True}


def native_stack(coarse: list[np.ndarray], sources: list[np.ndarray],
                 cell_size=(1.,1.), transition_cells=8.) -> list[np.ndarray]:
    """Continue measured slopes, then hand over smoothly at regional scale."""
    from .boundary_transition import transition_stack
    shape=sources[0].shape
    channels=[resize(z,shape) for z in coarse]
    factor=max((shape[0]-1)/max(coarse[0].shape[0]-1,1),
               (shape[1]-1)/max(coarse[0].shape[1]-1,1))
    width=transition_cells*factor*max(cell_size)
    return transition_stack(channels,sources,cell_size,width)


def anchor_stack(values: list[np.ndarray], sources: list[np.ndarray]) -> list[np.ndarray]:
    """Preserve fixed horizons and distribute positive gaps between fixed anchors."""
    result = [v.copy() for v in values]
    known = [np.isfinite(s) for s in sources]
    n=len(values)
    has_upper=np.zeros_like(known[0]); offset=np.zeros_like(values[0])
    for i in range(n):
        offset[known[i]]=sources[i][known[i]]-values[i][known[i]]
        has_upper |= known[i]
        result[i][has_upper]=values[i][has_upper]+offset[has_upper]
    has_lower=np.zeros_like(known[0]); offset.fill(0)
    for i in reversed(range(n)):
        offset[known[i]]=sources[i][known[i]]-values[i][known[i]]
        has_lower |= known[i]
        no_upper=~np.logical_or.reduce(known[:i+1])
        use=has_lower&no_upper
        result[i][use]=values[i][use]+offset[use]
    for ui in range(n-1):
        for li in range(ui+2,n):
            region=known[ui]&known[li]&~np.logical_or.reduce(known[ui+1:li])
            if not region.any():continue
            span=sources[li]-sources[ui]
            total=np.maximum(values[li]-values[ui],1e-6)
            for i in range(ui+1,li):
                result[i][region]=sources[ui][region]+span[region]*(values[i][region]-values[ui][region])/total[region]
    for z,s,k in zip(result,sources,known): z[k]=s[k]
    return result
