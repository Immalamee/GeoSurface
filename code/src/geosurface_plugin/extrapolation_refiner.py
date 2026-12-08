from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, zoom
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge, SGDRegressor


@dataclass
class RefinementResult:
    values: np.ndarray
    diagnostics: dict[str, Any]


def _coarse_shape(shape: tuple[int, int], max_dim: int) -> tuple[int, int]:
    ny, nx = shape
    factor = min(1.0, float(max_dim) / max(ny, nx))
    return max(48, int(round(ny * factor))), max(48, int(round(nx * factor)))


def _resize(array: np.ndarray, shape: tuple[int, int], order: int = 1) -> np.ndarray:
    if tuple(array.shape) == tuple(shape):
        return np.asarray(array).copy()
    factors = (shape[0] / array.shape[0], shape[1] / array.shape[1])
    return zoom(np.asarray(array), factors, order=order, mode="nearest", prefilter=order > 1)


def _nearest_fill(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.all():
        return np.asarray(values, dtype=np.float32).copy()
    if not valid.any():
        return np.zeros_like(values, dtype=np.float32)
    indices = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    out = np.asarray(values, dtype=np.float32).copy()
    out[~valid] = out[tuple(axis[~valid] for axis in indices)]
    return out


def _downsample_surface(values: np.ndarray, known: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    filled = _nearest_fill(values, known)
    v = _resize(filled, shape, order=1).astype(np.float32)
    support = _resize(known.astype(np.float32), shape, order=1)
    k = support >= 0.72
    v[~k] = np.nan
    return v, k


def _downsample_feature(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    valid = np.isfinite(values)
    filled = _nearest_fill(values, valid)
    return _resize(filled, shape, order=1).astype(np.float32)


def _robust_scale(values: np.ndarray, mask: np.ndarray) -> float:
    sample = np.asarray(values[mask], dtype=np.float64)
    if sample.size == 0:
        return 1.0
    q05, q95 = np.percentile(sample, [5.0, 95.0])
    scale = float(q95 - q05)
    if not math.isfinite(scale) or scale < 1.0e-8:
        scale = float(np.std(sample))
    return max(scale, 1.0e-6)


def _harmonic_fill(values: np.ndarray, known: np.ndarray, iterations: int = 48) -> np.ndarray:
    out = _nearest_fill(values, known).astype(np.float32)
    unknown = ~known
    if not unknown.any():
        return out

    for _ in range(iterations):
        p = np.pad(out, 1, mode="edge")
        avg4 = 0.25 * (p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1])
        avgd = 0.25 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        updated = 0.82 * avg4 + 0.18 * avgd
        delta = float(np.nanmax(np.abs(updated[unknown] - out[unknown]))) if unknown.any() else 0.0
        out[unknown] = updated[unknown]
        out[known] = values[known]
        if delta < 1.0e-3:
            break
    return out


def _trend_fill(values: np.ndarray, known: np.ndarray, degree: int = 2, max_samples: int = 60000, seed: int = 17, preserve_known: bool = True) -> np.ndarray:
    ny, nx = values.shape
    yy, xx = np.indices(values.shape, dtype=np.float64)
    xn = xx.ravel() / max(nx - 1, 1)
    yn = yy.ravel() / max(ny - 1, 1)
    cols = [np.ones(values.size), xn, yn]
    if degree >= 2:
        cols += [xn * xn, yn * yn, xn * yn]
    if degree >= 3:
        cols += [xn**3, yn**3, xn*xn*yn, xn*yn*yn]
    matrix = np.column_stack(cols)
    idx = np.flatnonzero(known.ravel())
    if idx.size > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(idx, max_samples, replace=False)
    target = values.ravel()[idx].astype(np.float64)
    center = float(np.median(target))
    scale = max(float(np.percentile(target, 95) - np.percentile(target, 5)), 1.0)
    model = Ridge(alpha=1.0e-4 * matrix.shape[1], fit_intercept=False)
    model.fit(matrix[idx], (target - center) / scale)
    pred = (center + scale * model.predict(matrix)).reshape(values.shape).astype(np.float32)
    if preserve_known:
        pred[known] = values[known]
    return pred


def _canonical_base(values: np.ndarray, train: np.ndarray, seed: int) -> np.ndarray:
    train_values = np.asarray(values, dtype=np.float32).copy()
    train_values[~train] = np.nan
    harmonic = _harmonic_fill(train_values, train, iterations=46)
    trend = _trend_fill(train_values, train, degree=2, seed=seed)

    distance = distance_transform_edt(~train).astype(np.float32)
    d80 = float(np.percentile(distance[~train], 80)) if (~train).any() else 1.0
    weight = np.clip(distance / max(d80, 1.0), 0.0, 1.0)
    out = (0.74 - 0.18 * weight) * harmonic + (0.26 + 0.18 * weight) * trend
    out[train] = values[train]
    return out.astype(np.float32)


def _surface_sector_map(mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    if coords.size == 0:
        cy, cx = (mask.shape[0] - 1) / 2, (mask.shape[1] - 1) / 2
    else:
        cy, cx = np.median(coords, axis=0)
    yy, xx = np.indices(mask.shape, dtype=np.float32)
    angle = (np.arctan2(yy - cy, xx - cx) + 2.0 * np.pi) % (2.0 * np.pi)
    return np.floor(angle / (0.5 * np.pi)).astype(np.int8) % 4


def _actual_depth_profile(known: np.ndarray) -> tuple[float, float, float]:
    unknown = ~known
    if not unknown.any():
        return 4.0, 8.0, 12.0
    d = distance_transform_edt(unknown)[unknown]
    return tuple(float(v) for v in np.percentile(d, [45, 75, 92]))


def _make_meta_folds(known: np.ndarray) -> list[dict[str, Any]]:
    inside = distance_transform_edt(known)
    q45, q75, q92 = _actual_depth_profile(known)
    max_inside = max(float(np.max(inside)), 3.0)
    depths = [
        max(3, min(int(round(q45 * 0.52)), int(max_inside * 0.34))),
        max(5, min(int(round(q75 * 0.68)), int(max_inside * 0.52))),
        max(7, min(int(round(q92 * 0.82)), int(max_inside * 0.70))),
    ]
    depths = sorted(set(depths))
    sectors = _surface_sector_map(known)
    rows: list[dict[str, Any]] = []
    for i, depth in enumerate(depths):
        hidden = known & (inside <= depth)
        train = known & ~hidden
        if np.count_nonzero(hidden) >= 800 and np.count_nonzero(train) >= 3000:
            rows.append({"name": f"ring_{depth}", "hidden": hidden, "train": train, "kind": "ring", "depth": depth, "split": "train" if i < len(depths)-1 else "valid"})
    directional_depth = depths[min(1, len(depths)-1)] if depths else 6
    unknown = ~known
    sector_sizes = [(sector, int(np.count_nonzero(unknown & (sectors == sector)))) for sector in range(4)]
    dominant = [sector for sector, _size in sorted(sector_sizes, key=lambda row: row[1], reverse=True)[:2]]
    for pos, sector in enumerate(dominant):
        hidden = known & (inside <= directional_depth) & (sectors == sector)
        train = known & ~hidden
        if np.count_nonzero(hidden) >= 500 and np.count_nonzero(train) >= 3000:
            rows.append({
                "name": f"sector_{sector}_{directional_depth}", "hidden": hidden, "train": train,
                "kind": "sector", "depth": directional_depth,
                "split": "train" if pos == 0 else "valid",
            })

    coords = np.argwhere(known)
    if coords.size:
        y0, x0 = np.percentile(coords, 58, axis=0).astype(int)
        h = max(8, known.shape[0] // 9)
        w = max(8, known.shape[1] // 9)
        block = np.zeros_like(known)
        block[max(0,y0-h//2):min(known.shape[0],y0+h//2), max(0,x0-w//2):min(known.shape[1],x0+w//2)] = True
        hidden = known & block
        train = known & ~hidden
        if np.count_nonzero(hidden) >= 500 and np.count_nonzero(train) >= 3000:
            rows.append({"name": "interior_block", "hidden": hidden, "train": train, "kind": "block", "depth": 0, "split": "valid"})

    if rows and not any(r["split"] == "train" for r in rows):
        rows[0]["split"] = "train"
    if rows and not any(r["split"] == "valid" for r in rows):
        rows[-1]["split"] = "valid"
    return rows


def _feature_family(name: str) -> str:
    text = name.lower().replace("ё", "е")
    text = re.sub(r"(?:^|_)(?:гравика|магнитка|gravity|magnetic|трансформанты)(?:_|$)", "_", text)
    text = re.sub(r"_(?:gr|mag)_?\d+$", "", text)
    text = re.sub(r"_\d+$", "", text)
    text = re.sub(r"\d+", "#", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or name.lower()


def _select_diverse_features(
    values: np.ndarray,
    known: np.ndarray,
    feature_arrays: list[np.ndarray],
    feature_names: list[str],
    max_features: int,
    seed: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    if not feature_arrays:
        return [], []
    rng = np.random.default_rng(seed)
    trend = _trend_fill(values, known, degree=2, max_samples=50000, seed=seed, preserve_known=False)
    residual = (values - trend).astype(np.float32)
    idx = np.flatnonzero(known.ravel())
    if idx.size > 24000:
        idx = rng.choice(idx, 24000, replace=False)
    target = residual.ravel()[idx].astype(np.float64)
    target -= np.mean(target)
    tstd = max(float(np.std(target)), 1.0e-9)
    yy, xx = np.unravel_index(idx, values.shape)
    quadrant = (yy >= np.median(yy)).astype(np.int8) * 2 + (xx >= np.median(xx)).astype(np.int8)
    raw_scores: list[dict[str, Any]] = []
    matrix_for_mi: list[np.ndarray] = []
    valid_indices: list[int] = []
    for j, arr in enumerate(feature_arrays):
        col = arr.ravel()[idx].astype(np.float64)
        finite = np.isfinite(col)
        if np.count_nonzero(finite) < max(500, int(0.9 * idx.size)):
            continue
        med = float(np.nanmedian(col)); col = np.where(finite, col, med)
        cstd = float(np.std(col))
        if cstd < 1.0e-9:
            continue
        centered = col - np.mean(col)
        corr = float(np.mean(centered * target) / (cstd * tstd))
        qcorrs = []
        for q in range(4):
            s = quadrant == q
            if np.count_nonzero(s) < 100:
                continue
            a = centered[s]; b = target[s]
            den = float(np.std(a) * np.std(b))
            if den > 1.0e-9:
                qcorrs.append(float(np.mean((a-a.mean())*(b-b.mean())) / den))
        if qcorrs:
            same_sign = sum(np.sign(v) == np.sign(corr) for v in qcorrs) / len(qcorrs)
            stability = 0.45 * same_sign + 0.55 * min(1.0, np.median(np.abs(qcorrs)) / max(abs(corr), 0.02))
        else:
            stability = 0.0
        raw_scores.append({
            "index": j, "name": feature_names[j], "family": _feature_family(feature_names[j]),
            "corr": corr, "stability": float(stability), "score": abs(corr) * (0.55 + 0.45 * stability),
        })
        matrix_for_mi.append((centered / cstd).astype(np.float32)); valid_indices.append(j)
    if matrix_for_mi:
        try:
            mat = np.column_stack(matrix_for_mi)
            mi = mutual_info_regression(mat, target, random_state=seed)
            max_mi = max(float(np.max(mi)), 1.0e-12)
            by_index = {row["index"]: row for row in raw_scores}
            for j, score in zip(valid_indices, mi):
                by_index[j]["mutual_info"] = float(score)
                by_index[j]["score"] += 0.08 * float(score) / max_mi
        except Exception:
            pass
    raw_scores.sort(key=lambda r: r["score"], reverse=True)
    selected: list[int] = []
    family_counts: dict[str, int] = {}
    source_counts = {"gravity": 0, "magnetic": 0}
    for row in raw_scores:
        if row["score"] < 0.025:
            continue
        family = row["family"]
        if family_counts.get(family, 0) >= 2:
            continue
        low = row["name"].lower()
        source = "magnetic" if ("магнит" in low or "mag_" in low) else "gravity"

        if source_counts[source] >= max(4, int(math.ceil(max_features * 0.78))):
            continue
        selected.append(int(row["index"]))
        family_counts[family] = family_counts.get(family, 0) + 1
        source_counts[source] += 1
        if len(selected) >= max_features:
            break
    if not selected:
        selected = [int(r["index"]) for r in raw_scores[:max_features]]
    selected_rows = [r for r in raw_scores if r["index"] in set(selected)]
    return selected, selected_rows


def _normalization_stats(arrays: list[np.ndarray]) -> list[tuple[float, float]]:
    stats = []
    for arr in arrays:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            stats.append((0.0, 1.0)); continue
        med = float(np.median(finite))
        scale = max(float(np.percentile(finite, 95) - np.percentile(finite, 5)), 1.0e-6)
        stats.append((med, scale))
    return stats


def _design_context(
    base: np.ndarray, nearest: np.ndarray, train: np.ndarray, robust_scale: float
) -> dict[str, Any]:
    distance_map = distance_transform_edt(~train).astype(np.float32)
    base_center = float(np.nanmedian(base[train])) if train.any() else float(np.nanmedian(base))
    nearest_center = float(np.nanmedian(nearest[train])) if train.any() else float(np.nanmedian(nearest))
    grad_y, grad_x = np.gradient(gaussian_filter(base.astype(np.float32), 1.1))
    gradient_map = np.sqrt(grad_x * grad_x + grad_y * grad_y).astype(np.float32) / max(robust_scale, 1.0e-6)
    return {
        "distance": distance_map, "base_center": base_center,
        "nearest_center": nearest_center, "gradient": gradient_map,
    }


def _design_matrix(
    shape: tuple[int, int],
    base: np.ndarray,
    nearest: np.ndarray,
    train: np.ndarray,
    feature_arrays: list[np.ndarray],
    feature_stats: list[tuple[float, float]],
    indices: np.ndarray | None,
    robust_scale: float,
    max_reference_distance: float,
    context: dict[str, Any] | None = None,
) -> np.ndarray:
    ny, nx = shape
    if indices is None:
        indices = np.arange(ny * nx, dtype=np.int64)
    yy, xx = np.unravel_index(indices, shape)
    xn = xx.astype(np.float32) / max(nx - 1, 1)
    yn = yy.astype(np.float32) / max(ny - 1, 1)
    radius = np.sqrt((xn - 0.5)**2 + (yn - 0.5)**2).astype(np.float32)
    angle = np.arctan2(yn - 0.5, xn - 0.5).astype(np.float32)
    context = context or _design_context(base, nearest, train, robust_scale)
    distance = context["distance"].ravel()[indices].astype(np.float32)
    dn = np.clip(distance / max(max_reference_distance, 1.0), 0.0, 2.5)
    base_center = float(context["base_center"])
    nearest_center = float(context["nearest_center"])
    grad = context["gradient"].ravel()[indices].astype(np.float32)
    cols: list[np.ndarray] = [
        xn, yn, radius,
        np.sin(angle), np.cos(angle),
        dn, dn*dn,
        ((base.ravel()[indices] - base_center) / robust_scale).astype(np.float32),
        ((nearest.ravel()[indices] - nearest_center) / robust_scale).astype(np.float32),
        grad.astype(np.float32),
    ]
    for arr, (med, scale) in zip(feature_arrays, feature_stats):
        z = np.clip(((arr.ravel()[indices] - med) / scale).astype(np.float32), -4.0, 4.0)
        cols.append(z)
        cols.append(np.tanh(z).astype(np.float32))
        cols.append((z * np.clip(dn, 0.0, 1.5)).astype(np.float32))
    cols.append((((base.ravel()[indices] - base_center) / robust_scale) * np.clip(dn, 0.0, 1.5)).astype(np.float32))
    return np.column_stack(cols).astype(np.float32)


def _metric(truth: np.ndarray, pred: np.ndarray, scale: float) -> dict[str, float]:
    valid = np.isfinite(truth) & np.isfinite(pred)
    if np.count_nonzero(valid) == 0:
        return {"n": 0, "p80": float("inf"), "p95": float("inf"), "mae": float("inf"), "bias": float("inf"), "normalized_p80": float("inf"), "normalized_p95": float("inf")}
    err = pred[valid].astype(np.float64) - truth[valid].astype(np.float64)
    ae = np.abs(err)
    return {
        "n": int(ae.size), "mae": float(np.mean(ae)), "p80": float(np.percentile(ae,80)),
        "p95": float(np.percentile(ae,95)), "bias": float(np.mean(err)),
        "normalized_p80": float(np.percentile(ae,80)/scale), "normalized_p95": float(np.percentile(ae,95)/scale),
    }


class _TorchResidual:
    def __init__(self, input_dim: int, seed: int, use_gpu: bool):
        import torch
        torch.manual_seed(seed)
        self.torch = torch
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        self.model = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 96), torch.nn.SiLU(), torch.nn.Dropout(0.04),
            torch.nn.Linear(96, 64), torch.nn.SiLU(), torch.nn.Dropout(0.03),
            torch.nn.Linear(64, 32), torch.nn.SiLU(),
            torch.nn.Linear(32, 1),
        ).to(self.device)

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int) -> None:
        torch = self.torch
        rng = np.random.default_rng(seed)
        if x.shape[0] > 110000:
            idx = rng.choice(x.shape[0], 110000, replace=False)
            x, y = x[idx], y[idx]
        order = rng.permutation(x.shape[0])
        split = max(1000, int(0.88*x.shape[0]))
        train_i, valid_i = order[:split], order[split:]
        tx = torch.as_tensor(x[train_i], dtype=torch.float32)
        ty = torch.as_tensor(y[train_i,None], dtype=torch.float32)
        vx = torch.as_tensor(x[valid_i], dtype=torch.float32, device=self.device)
        vy = torch.as_tensor(y[valid_i,None], dtype=torch.float32, device=self.device)
        ds = torch.utils.data.TensorDataset(tx,ty)
        loader = torch.utils.data.DataLoader(ds,batch_size=4096,shuffle=True,pin_memory=self.device.type=="cuda")
        opt = torch.optim.AdamW(self.model.parameters(),lr=1.8e-3,weight_decay=2.0e-4)
        loss_fn = torch.nn.SmoothL1Loss(beta=0.035)
        best=None; best_loss=float("inf"); patience=0
        for _ in range(30):
            self.model.train()
            for bx,by in loader:
                bx=bx.to(self.device,non_blocking=True); by=by.to(self.device,non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss=loss_fn(self.model(bx),by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),3.0)
                opt.step()
            self.model.eval()
            with torch.no_grad():
                vl=float(loss_fn(self.model(vx),vy).item())
            if vl < best_loss-1e-5:
                best_loss=vl; best={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}; patience=0
            else:
                patience+=1
                if patience>=5: break
        if best is not None:
            self.model.load_state_dict(best)

    def predict(self, x: np.ndarray) -> np.ndarray:
        torch=self.torch
        self.model.eval(); out=[]
        with torch.no_grad():
            for start in range(0,x.shape[0],180000):
                t=torch.as_tensor(x[start:start+180000],dtype=torch.float32,device=self.device)
                out.append(self.model(t).squeeze(1).detach().cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def _fit_models(x: np.ndarray, y: np.ndarray, seed: int, allow_neural: bool, use_gpu: bool, requested: set[str] | None = None) -> dict[str, Any]:
    requested = requested or {"ridge", "huber_sgd", "neural"}
    models: dict[str, Any] = {}
    if "ridge" in requested:
        ridge = Ridge(alpha=max(0.055*x.shape[1],0.35), fit_intercept=True)
        ridge.fit(x,y); models["ridge"] = ridge
    if "huber_sgd" in requested:
        sgd = SGDRegressor(
            loss="huber", epsilon=1.25, penalty="elasticnet", alpha=1.5e-4,
            l1_ratio=0.04, max_iter=1800, tol=2.0e-5, average=True,
            random_state=seed, learning_rate="adaptive", eta0=0.008,
        )
        sgd.fit(x,y); models["huber_sgd"] = sgd
    if allow_neural and "neural" in requested:
        try:
            import torch
            neural_allowed = bool(use_gpu and torch.cuda.is_available()) or os.environ.get("GEOSURFACE_ALLOW_CPU_NEURAL") == "1"
            if neural_allowed:
                nn=_TorchResidual(x.shape[1],seed,use_gpu); nn.fit(x,y,seed); models["neural"] = nn
        except Exception:
            pass
    return models


def _predict(model: Any, x: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(x),dtype=np.float32)


def refine_extrapolation(
    values: np.ndarray,
    known: np.ndarray,
    base: np.ndarray,
    feature_arrays: list[np.ndarray],
    feature_names: list[str],
    robust_scale: float,
    *,
    seed: int = 1977,
    max_dim: int = 620,
    max_features: int = 16,
    max_rows_per_fold: int = 22000,
    allow_neural: bool = True,
    use_gpu: bool = True,
) -> RefinementResult:


    if not (~known).any() or np.count_nonzero(known) < 8000 or not feature_arrays:
        return RefinementResult(base, {"applied": False, "reason": "Недостаточно данных для masked-extrapolation обучения"})
    rng=np.random.default_rng(seed)
    shape=_coarse_shape(values.shape,max_dim)
    work_values, work_known=_downsample_surface(values,known,shape)
    work_base=_resize(base,shape,order=1).astype(np.float32)
    work_features=[_downsample_feature(a,shape) for a in feature_arrays]
    selected, selected_rows=_select_diverse_features(work_values,work_known,work_features,feature_names,max_features,seed)
    if len(selected)<2:
        return RefinementResult(base,{"applied":False,"reason":"Трансформанты не дали устойчивых признаков","selected_features":[feature_names[i] for i in selected]})
    work_selected=[work_features[i] for i in selected]
    stats=_normalization_stats(work_selected)
    folds=_make_meta_folds(work_known)
    train_folds=[f for f in folds if f["split"]=="train"]
    valid_folds=[f for f in folds if f["split"]=="valid"]
    if not train_folds or not valid_folds:
        return RefinementResult(base,{"applied":False,"reason":"Не удалось сформировать независимые spatial folds"})
    actual_q92=_actual_depth_profile(work_known)[2]
    x_train=[]; y_train=[]
    train_fold_rows=[]
    for fold_no,fold in enumerate(train_folds):
        fold_base=_canonical_base(work_values,fold["train"],seed+fold_no)
        nearest=_nearest_fill(work_values,fold["train"])
        idx=np.flatnonzero(fold["hidden"].ravel())
        if idx.size>max_rows_per_fold: idx=rng.choice(idx,max_rows_per_fold,replace=False)
        context = _design_context(fold_base, nearest, fold["train"], robust_scale)
        x=_design_matrix(shape,fold_base,nearest,fold["train"],work_selected,stats,idx,robust_scale,actual_q92,context)
        target=((work_values.ravel()[idx]-fold_base.ravel()[idx])/robust_scale).astype(np.float32)
        target=np.clip(target,-0.75,0.75)
        x_train.append(x); y_train.append(target)
        train_fold_rows.append({"fold":fold["name"],"samples":int(idx.size)})
    x_train=np.vstack(x_train); y_train=np.concatenate(y_train)
    if x_train.shape[0]>150000:
        idx=rng.choice(x_train.shape[0],150000,replace=False); x_train=x_train[idx]; y_train=y_train[idx]
    models=_fit_models(x_train,y_train,seed,allow_neural,use_gpu)
    candidate_names=["base"]+list(models)

    if "huber_sgd" in models and "neural" in models: candidate_names.append("huber_neural")
    if "ridge" in models and "huber_sgd" in models: candidate_names.append("ridge_huber")
    alphas=(0.35,0.55,0.75,1.0)
    validation_rows=[]
    aggregated={name:{a:[] for a in alphas} for name in candidate_names if name!="base"}
    truth_chunks=[]; base_chunks=[]; fold_chunk_ids=[]
    for fold_no,fold in enumerate(valid_folds):
        fold_base=_canonical_base(work_values,fold["train"],seed+100+fold_no)
        nearest=_nearest_fill(work_values,fold["train"])
        idx=np.flatnonzero(fold["hidden"].ravel())
        if idx.size>max_rows_per_fold*2: idx=rng.choice(idx,max_rows_per_fold*2,replace=False)
        context = _design_context(fold_base, nearest, fold["train"], robust_scale)
        x=_design_matrix(shape,fold_base,nearest,fold["train"],work_selected,stats,idx,robust_scale,actual_q92,context)
        truth=work_values.ravel()[idx].astype(np.float32); b=fold_base.ravel()[idx].astype(np.float32)
        pred_corr={name:_predict(model,x) for name,model in models.items()}
        if "huber_sgd" in pred_corr and "neural" in pred_corr: pred_corr["huber_neural"]=0.45*pred_corr["huber_sgd"]+0.55*pred_corr["neural"]
        if "ridge" in pred_corr and "huber_sgd" in pred_corr: pred_corr["ridge_huber"]=0.40*pred_corr["ridge"]+0.60*pred_corr["huber_sgd"]
        truth_chunks.append(truth); base_chunks.append(b); fold_chunk_ids.append(np.full(truth.size,fold_no,dtype=np.int16))
        for name,corr in pred_corr.items():
            for alpha in alphas:
                aggregated[name][alpha].append((b+np.float32(alpha*robust_scale)*corr).astype(np.float32))
    truth_all=np.concatenate(truth_chunks); base_all=np.concatenate(base_chunks); fold_ids=np.concatenate(fold_chunk_ids)
    base_metrics=_metric(truth_all,base_all,robust_scale)
    base_worst=max((_metric(truth_all[fold_ids==i],base_all[fold_ids==i],robust_scale)["normalized_p80"] for i in range(len(valid_folds))),default=base_metrics["normalized_p80"])
    best={"name":"base","alpha":0.0,"metrics":base_metrics,"worst":base_worst,"prediction":base_all}
    for name,by_alpha in aggregated.items():
        for alpha,chunks in by_alpha.items():
            pred=np.concatenate(chunks)
            met=_metric(truth_all,pred,robust_scale)
            worst=max((_metric(truth_all[fold_ids==i],pred[fold_ids==i],robust_scale)["normalized_p80"] for i in range(len(valid_folds))),default=met["normalized_p80"])
            score=met["normalized_p80"]+0.30*met["normalized_p95"]+0.20*worst+0.08*abs(met["bias"])/robust_scale
            best_score=best["metrics"]["normalized_p80"]+0.30*best["metrics"]["normalized_p95"]+0.20*best["worst"]+0.08*abs(best["metrics"]["bias"])/robust_scale
            if score<best_score:
                best={"name":name,"alpha":alpha,"metrics":met,"worst":worst,"prediction":pred}
    gain=(base_metrics["normalized_p80"]-best["metrics"]["normalized_p80"])/max(base_metrics["normalized_p80"],1e-9)
    tail_ok=best["metrics"]["normalized_p95"]<=base_metrics["normalized_p95"]*1.01
    worst_ok=best["worst"]<=base_worst*0.985
    bias_ok=abs(best["metrics"]["bias"])<=max(abs(base_metrics["bias"])*1.20,0.025*robust_scale)
    accepted=best["name"]!="base" and gain>=0.035 and tail_ok and worst_ok and bias_ok
    diagnostics={
        "applied":bool(accepted), "method":best["name"], "alpha":float(best["alpha"]),
        "selected_feature_indices":selected, "selected_features":[feature_names[i] for i in selected],
        "feature_selection":selected_rows, "training_folds":train_fold_rows,
        "validation_folds":[f["name"] for f in valid_folds],
        "base_validation":base_metrics, "refined_validation":best["metrics"],
        "base_worst_fold_normalized_p80":float(base_worst), "refined_worst_fold_normalized_p80":float(best["worst"]),
        "validation_gain_percent":float(gain*100.0), "tail_gate":bool(tail_ok), "worst_fold_gate":bool(worst_ok), "bias_gate":bool(bias_ok),
        "available_models":list(models), "work_shape":list(shape),
    }
    if not accepted:
        diagnostics["reason"]="Masked-extrapolation correction did not pass the independent no-regression gate"
        return RefinementResult(base,diagnostics)

    all_x=[]; all_y=[]
    for fold_no,fold in enumerate(folds):
        fold_base=_canonical_base(work_values,fold["train"],seed+300+fold_no)
        nearest=_nearest_fill(work_values,fold["train"])
        idx=np.flatnonzero(fold["hidden"].ravel())
        if idx.size>max_rows_per_fold: idx=rng.choice(idx,max_rows_per_fold,replace=False)
        context = _design_context(fold_base, nearest, fold["train"], robust_scale)
        all_x.append(_design_matrix(shape,fold_base,nearest,fold["train"],work_selected,stats,idx,robust_scale,actual_q92,context))
        all_y.append(np.clip((work_values.ravel()[idx]-fold_base.ravel()[idx])/robust_scale,-0.75,0.75).astype(np.float32))
    final_x=np.vstack(all_x); final_y=np.concatenate(all_y)
    if final_x.shape[0]>180000:
        idx=rng.choice(final_x.shape[0],180000,replace=False); final_x=final_x[idx]; final_y=final_y[idx]
    needed=set()
    if best["name"] in ("huber_neural",): needed={"huber_sgd","neural"}
    elif best["name"] in ("ridge_huber",): needed={"ridge","huber_sgd"}
    else: needed={best["name"]}
    final_models=_fit_models(final_x,final_y,seed+11,"neural" in needed,use_gpu,requested=needed)

    selected_full=[]
    for i in selected:
        arr=np.asarray(feature_arrays[i],dtype=np.float32)
        selected_full.append(arr if np.isfinite(arr).all() else _nearest_fill(arr,np.isfinite(arr)))
    full_stats=stats
    nearest_full=_nearest_fill(values,known)
    full_context=_design_context(base,nearest_full,known,robust_scale)
    distance_full=full_context["distance"]
    full_q92=_actual_depth_profile(known)[2]
    correction=np.empty(values.size,dtype=np.float32)
    for start in range(0,values.size,160000):
        end=min(values.size,start+160000); idx=np.arange(start,end,dtype=np.int64)
        x=_design_matrix(values.shape,base,nearest_full,known,selected_full,full_stats,idx,robust_scale,full_q92,full_context)
        preds={name:_predict(model,x) for name,model in final_models.items() if name in needed}
        if best["name"]=="huber_neural": corr=0.45*preds["huber_sgd"]+0.55*preds["neural"]
        elif best["name"]=="ridge_huber": corr=0.40*preds["ridge"]+0.60*preds["huber_sgd"]
        else: corr=preds[best["name"]]
        correction[start:end]=corr.astype(np.float32)
    correction=correction.reshape(values.shape)*np.float32(robust_scale*best["alpha"])
    train_abs=np.abs(final_y*robust_scale)
    limit=max(float(np.percentile(train_abs,98.5))*1.15,0.015*robust_scale)
    correction=np.clip(correction,-limit,limit)

    support=np.ones(values.shape,dtype=np.float32)
    beyond=np.maximum(0.0,distance_full-full_q92)
    support=np.exp(-beyond/max(full_q92*1.35,1.0)).astype(np.float32)
    output=(base+support*correction).astype(np.float32)
    output[known]=values[known]
    diagnostics["correction_limit"] = float(limit)
    diagnostics["native_distance_q92"] = float(full_q92)
    return RefinementResult(output,diagnostics)
