from __future__ import annotations

from .continuous_routing import distance_weights, distance_levels, sector_weights

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from .joint_surface_refiner import (
    _canonical_base,
    _coarse_shape,
    _downsample_feature,
    _downsample_surface,
    _family,
    _make_joint_folds,
    _metric,
    _resize,
    _trend_fill,
    _zone_masks,
)


@dataclass
class FullStackResult:
    values: list[np.ndarray]
    diagnostics: dict[str, Any]


def _nearest_fill(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.all():
        return np.asarray(values, dtype=np.float32).copy()
    if not valid.any():
        return np.zeros_like(values, dtype=np.float32)
    _, indices = distance_transform_edt(~valid, return_indices=True)
    out = np.asarray(values, dtype=np.float32).copy()
    out[~valid] = out[tuple(axis[~valid] for axis in indices)]
    return out


def _robust_stats(arr: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    sample = np.asarray(arr[mask], dtype=np.float64)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 0.0, 1.0
    med = float(np.median(sample))
    q10, q90 = np.percentile(sample, [10.0, 90.0])
    scale = float(q90 - q10)
    if not math.isfinite(scale) or scale < 1.0e-8:
        scale = float(np.std(sample))
    return med, max(scale, 1.0e-6)


def _standardize(arr: np.ndarray, stats: tuple[float, float]) -> np.ndarray:
    med, scale = stats
    return np.clip((np.asarray(arr, dtype=np.float32) - med) / scale, -6.0, 6.0).astype(np.float32)


def _feature_family(name: str) -> str:
    text = _family(name)
    text = re.sub(r"(?:^|_)(?:gr|mag|gravity|magnetic)(?:_|$)", "_", text)
    return re.sub(r"_+", "_", text).strip("_") or name.lower()


def _select_surface_features(
    values: np.ndarray,
    known: np.ndarray,
    features: list[np.ndarray],
    names: list[str],
    preferred: list[int],
    max_features: int,
    seed: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    trend = _trend_fill(values, known, 2, seed, preserve_known=False)
    residual = np.zeros_like(values, dtype=np.float32)
    residual[known] = values[known] - trend[known]
    idx = np.flatnonzero(known.ravel())
    rng = np.random.default_rng(seed)
    if idx.size > 26000:
        idx = rng.choice(idx, 26000, replace=False)
    target = residual.ravel()[idx].astype(np.float64)
    target -= float(np.mean(target))
    target /= max(float(np.std(target)), 1.0e-9)
    rows: list[dict[str, Any]] = []
    preferred_set = {int(v) for v in preferred}
    for j, arr in enumerate(features):
        col = np.asarray(arr, dtype=np.float32).ravel()[idx].astype(np.float64)
        finite = np.isfinite(col)
        if np.count_nonzero(finite) < max(500, int(0.94 * col.size)):
            continue
        med = float(np.nanmedian(col))
        col = np.where(finite, col, med)
        col -= float(np.mean(col))
        std = float(np.std(col))
        if std < 1.0e-9:
            continue
        col /= std
        corr = abs(float(np.mean(col * target)))

        work = np.asarray(arr, dtype=np.float32)
        gx = np.gradient(work, axis=1).ravel()[idx].astype(np.float64)
        gy = np.gradient(work, axis=0).ravel()[idx].astype(np.float64)
        rgx = np.gradient(residual, axis=1).ravel()[idx].astype(np.float64)
        rgy = np.gradient(residual, axis=0).ravel()[idx].astype(np.float64)
        grad_score = 0.0
        for a, b in ((gx, rgx), (gy, rgy)):
            sa, sb = float(np.std(a)), float(np.std(b))
            if sa > 1.0e-9 and sb > 1.0e-9:
                grad_score += 0.5 * abs(float(np.mean((a - np.mean(a)) / sa * (b - np.mean(b)) / sb)))
        score = 0.70 * corr + 0.30 * grad_score + (0.035 if j in preferred_set else 0.0)
        rows.append({
            "index": int(j), "name": names[j], "family": _feature_family(names[j]),
            "score": float(score), "value_correlation": float(corr),
            "gradient_agreement": float(grad_score), "preferred": bool(j in preferred_set),
        })
    rows.sort(key=lambda row: row["score"], reverse=True)
    selected: list[int] = []
    family_count: dict[str, int] = {}
    gravity = magnetic = 0
    for row in rows:
        if row["score"] < 0.025 and len(selected) >= max(6, max_features // 2):
            continue
        fam = str(row["family"])
        if family_count.get(fam, 0) >= 2:
            continue
        low = str(row["name"]).lower()
        is_mag = "mag" in low or "магнит" in low
        is_grav = "gr" in low or "грав" in low or "gravity" in low
        if is_mag and magnetic >= max(3, max_features // 3):
            continue
        if is_grav and gravity >= max_features - 2:
            continue
        selected.append(int(row["index"]))
        family_count[fam] = family_count.get(fam, 0) + 1
        magnetic += int(is_mag)
        gravity += int(is_grav)
        if len(selected) >= max_features:
            break
    if len(selected) < min(6, len(features)):
        for row in rows:
            j = int(row["index"])
            if j not in selected:
                selected.append(j)
            if len(selected) >= min(max_features, len(features)):
                break
    return selected, rows[: max(30, max_features * 2)]


def _anchor_geometry(values: np.ndarray, train: np.ndarray) -> list[np.ndarray]:
    distance, indices = distance_transform_edt(~train, return_indices=True)
    yy, xx = np.indices(train.shape, dtype=np.float32)
    ay = indices[0].astype(np.float32)
    ax = indices[1].astype(np.float32)
    norm = np.maximum(distance.astype(np.float32), 1.0)
    dx = (ax - xx) / norm
    dy = (ay - yy) / norm
    anchor = values[indices[0], indices[1]].astype(np.float32)
    med, scale = _robust_stats(values, train)
    anchor = np.clip((anchor - med) / scale, -5.0, 5.0).astype(np.float32)
    d = distance.astype(np.float32)
    q90 = float(np.percentile(d[~train], 90.0)) if np.any(~train) else 1.0
    dn = np.clip(d / max(q90, 1.0), 0.0, 3.0).astype(np.float32)
    return [dn, dx.astype(np.float32), dy.astype(np.float32), anchor]


def _design_arrays(
    base: np.ndarray,
    train: np.ndarray,
    zfeatures: list[np.ndarray],
    other_bases: list[np.ndarray],
    base_stats: tuple[float, float],
) -> list[np.ndarray]:
    ny, nx = base.shape
    yy, xx = np.indices(base.shape, dtype=np.float32)
    xn = xx / max(nx - 1, 1)
    yn = yy / max(ny - 1, 1)
    arrays: list[np.ndarray] = [xn, yn]
    for freq in (1.0, 2.0, 4.0, 8.0):
        arrays.extend([
            np.sin(2.0 * np.pi * freq * xn).astype(np.float32),
            np.cos(2.0 * np.pi * freq * xn).astype(np.float32),
            np.sin(2.0 * np.pi * freq * yn).astype(np.float32),
            np.cos(2.0 * np.pi * freq * yn).astype(np.float32),
        ])
    arrays.extend(_anchor_geometry(base, train))
    bz = _standardize(base, base_stats)
    arrays.extend([
        bz,
        np.gradient(bz, axis=1).astype(np.float32),
        np.gradient(bz, axis=0).astype(np.float32),
        (gaussian_filter(bz, 1.2) - gaussian_filter(bz, 4.0)).astype(np.float32),
        (gaussian_filter(bz, 3.5) - gaussian_filter(bz, 11.0)).astype(np.float32),
    ])
    for z in zfeatures:
        arrays.extend([
            z,
            (gaussian_filter(z, 0.8) - gaussian_filter(z, 2.4)).astype(np.float32),
            (gaussian_filter(z, 2.4) - gaussian_filter(z, 7.5)).astype(np.float32),
        ])
    for other in other_bases:
        omed, oscale = _robust_stats(other, train)
        oz = np.clip((other - omed) / oscale, -5.0, 5.0).astype(np.float32)
        arrays.extend([oz, (oz - bz).astype(np.float32)])
    return arrays


def _matrix(arrays: list[np.ndarray], idx: np.ndarray) -> np.ndarray:
    return np.column_stack([a.ravel()[idx] for a in arrays]).astype(np.float32)


class _KNNAnalog:
    def __init__(self, seed: int, max_train: int = 24000):
        self.seed = int(seed)
        self.max_train = int(max_train)
        self.columns: np.ndarray | None = None
        self.center: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.model: KNeighborsRegressor | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        variance = np.var(x, axis=0)
        count = min(7, x.shape[1])
        self.columns = np.argsort(variance)[-count:]
        compact = np.asarray(x[:, self.columns], dtype=np.float32)
        self.center = np.median(compact, axis=0).astype(np.float32)
        q10 = np.percentile(compact, 10.0, axis=0)
        q90 = np.percentile(compact, 90.0, axis=0)
        self.scale = np.maximum(q90 - q10, 1.0e-5).astype(np.float32)
        compact = np.clip((compact - self.center) / self.scale, -5.0, 5.0)
        rng = np.random.default_rng(self.seed)
        if compact.shape[0] > self.max_train:
            idx = rng.choice(compact.shape[0], self.max_train, replace=False)
            compact = compact[idx]
            y = y[idx]
        self.model = KNeighborsRegressor(n_neighbors=12, weights="distance", algorithm="kd_tree", leaf_size=48, p=2, n_jobs=-1)
        self.model.fit(compact, y)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.columns is None or self.center is None or self.scale is None or self.model is None:
            raise RuntimeError("KNN analogue model is not fitted")
        compact = np.clip((np.asarray(x[:, self.columns], dtype=np.float32) - self.center) / self.scale, -5.0, 5.0)
        return np.asarray(self.model.predict(compact), dtype=np.float32)


class _RegressionKrigingApprox:


    def __init__(self, seed: int, max_train: int = 30000):
        self.seed = int(seed)
        self.max_train = int(max_train)
        self.mean = Ridge(alpha=2.0, fit_intercept=True)
        self.local: KNeighborsRegressor | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        self.mean.fit(x, y, sample_weight=sample_weight)
        residual = y - self.mean.predict(x)
        coords = np.asarray(x[:, :2], dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        if coords.shape[0] > self.max_train:
            idx = rng.choice(coords.shape[0], self.max_train, replace=False)
            coords = coords[idx]
            residual = residual[idx]
        self.local = KNeighborsRegressor(
            n_neighbors=20, weights="distance", algorithm="kd_tree", leaf_size=56, p=2, n_jobs=-1
        )
        self.local.fit(coords, residual)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.local is None:
            raise RuntimeError("Regression-kriging expert is not fitted")
        mean = np.asarray(self.mean.predict(x), dtype=np.float32)
        residual = np.asarray(self.local.predict(np.asarray(x[:, :2], dtype=np.float32)), dtype=np.float32)
        return mean + residual


class _RFFRidge:
    def __init__(self, seed: int, components: int = 192):
        self.mapper = RBFSampler(gamma=None, n_components=components, random_state=seed)
        self.model = Ridge(alpha=2.0, fit_intercept=True)

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        gamma = 1.0 / max(float(x.shape[1]), 1.0)
        self.mapper.gamma = gamma
        z = self.mapper.fit_transform(x).astype(np.float32)
        self.model.fit(z, y, sample_weight=sample_weight)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(self.mapper.transform(x)), dtype=np.float32)


def _fit_experts(x: np.ndarray, y: np.ndarray, seed: int) -> dict[str, Any]:
    ridge = Ridge(alpha=max(1.0, 0.018 * x.shape[1]), fit_intercept=True)
    ridge.fit(x, y)
    rff = _RFFRidge(seed, components=min(224, max(112, 2 * x.shape[1])))
    rff.fit(x, y)
    forest = ExtraTreesRegressor(
        n_estimators=48, max_depth=17, min_samples_leaf=22, max_features=0.68,
        n_jobs=-1, random_state=seed,
    )
    forest.fit(x, y)
    analog = _KNNAnalog(seed, max_train=22000)
    analog.fit(x, y)
    kriging = _RegressionKrigingApprox(seed, max_train=28000)
    kriging.fit(x, y)
    return {
        "stack_ridge": ridge,
        "stack_rff": rff,
        "stack_forest": forest,
        "stack_analog": analog,
        "stack_regression_kriging": kriging,
    }


def _predict_experts(models: dict[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
    return {name: np.asarray(model.predict(x), dtype=np.float32) for name, model in models.items()}


def _huber_nnls(predictions: np.ndarray, target: np.ndarray) -> np.ndarray:
    if predictions.shape[0] < 20:
        return np.zeros(predictions.shape[1], dtype=np.float64)
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    weights = np.ones(y.size, dtype=np.float64)
    coef = np.zeros(p.shape[1], dtype=np.float64)
    for _ in range(4):
        wp = p * np.sqrt(weights)[:, None]
        wy = y * np.sqrt(weights)
        reg = 0.035
        aug_x = np.vstack([wp, math.sqrt(reg) * np.eye(p.shape[1])])
        aug_y = np.concatenate([wy, np.zeros(p.shape[1])])
        coef, _ = nnls(aug_x, aug_y)
        total = float(np.sum(coef))
        if total > 1.0e-12:


            coef /= total
        residual = y - p @ coef
        delta = max(float(np.percentile(np.abs(residual), 65.0)), 0.04)
        weights = np.minimum(1.0, delta / np.maximum(np.abs(residual), 1.0e-6))
    return coef


def _score(metric: dict[str, float], worst: float) -> float:
    return (
        float(metric["normalized_p80"]) + 0.34 * float(metric["normalized_p95"])
        + 0.22 * float(worst) + 0.10 * abs(float(metric.get("bias", 0.0)))
        + 0.10 * max(0.0, 0.55 - float(metric.get("r2", 0.0)))
    )


def _fit_crossfit_stack(
    truth: np.ndarray,
    base: np.ndarray,
    fold_ids: np.ndarray,
    zone_ids: np.ndarray,
    expert_predictions: dict[str, np.ndarray],
    scale: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    expert_names = list(expert_predictions)
    matrix = np.column_stack([expert_predictions[name] for name in expert_names]).astype(np.float64)
    target = ((truth - base) / max(scale, 1.0e-6)).astype(np.float64)
    oof = np.zeros_like(target, dtype=np.float64)
    weight_rows: dict[str, list[np.ndarray]] = {z: [] for z in ("near", "middle", "far")}
    zone_map = {"near": 0, "middle": 1, "far": 2}
    unique_folds = np.unique(fold_ids)
    for held in unique_folds:
        for zname, zid in zone_map.items():
            train = (fold_ids != held) & (zone_ids == zid)
            test = (fold_ids == held) & (zone_ids == zid)
            if np.count_nonzero(test) == 0:
                continue
            if np.count_nonzero(train) < max(120, 8 * matrix.shape[1]):
                train = fold_ids != held
            coef = _huber_nnls(matrix[train], target[train])
            oof[test] = matrix[test] @ coef
            weight_rows[zname].append(coef)
    final_weights: dict[str, dict[str, float]] = {}
    for zname, zid in zone_map.items():
        select = zone_ids == zid
        coef = _huber_nnls(matrix[select], target[select]) if np.count_nonzero(select) >= 120 else np.zeros(matrix.shape[1])
        final_weights[zname] = {name: float(value) for name, value in zip(expert_names, coef) if value >= 1.0e-4}
    base_metric = _metric(truth, base, scale)
    base_worst = max(_metric(truth[fold_ids == f], base[fold_ids == f], scale)["normalized_p80"] for f in unique_folds)
    raw = base + np.float32(scale) * oof.astype(np.float32)
    safe = None
    for shrink in (1.0, 0.92, 0.84, 0.76, 0.68, 0.60, 0.52, 0.44, 0.36, 0.30, 0.24, 0.18, 0.12, 0.08, 0.05):
        pred = base + np.float32(shrink) * (raw - base)
        metric = _metric(truth, pred, scale)
        worst = max(_metric(truth[fold_ids == f], pred[fold_ids == f], scale)["normalized_p80"] for f in unique_folds)
        gain = (base_metric["normalized_p80"] - metric["normalized_p80"]) / max(base_metric["normalized_p80"], 1.0e-9)
        tail_ok = metric["normalized_p95"] <= base_metric["normalized_p95"] * 1.012
        worst_ok = worst <= base_worst * 1.012
        r2_ok = metric["r2"] >= base_metric.get("r2", -1.0) - 0.015
        if gain >= 0.018 and tail_ok and worst_ok and r2_ok:
            row = {
                "shrink": float(shrink), "metric": metric, "worst": float(worst),
                "gain": float(gain), "score": float(_score(metric, worst) + 0.0015 * shrink),
            }
            if safe is None or row["score"] < safe["score"]:
                safe = row
    diag = {
        "expert_names": expert_names,
        "zone_weights": final_weights,
        "base_validation": base_metric,
        "base_worst_fold_normalized_p80": float(base_worst),
    }
    if safe is None:
        diag.update({
            "applied": False, "validation_gain_percent": 0.0,
            "refined_validation": base_metric,
            "refined_worst_fold_normalized_p80": float(base_worst),
            "safe_crossfit_shrink": 0.0,
        })
    else:
        diag.update({
            "applied": True, "validation_gain_percent": float(100.0 * safe["gain"]),
            "refined_validation": safe["metric"],
            "refined_worst_fold_normalized_p80": float(safe["worst"]),
            "safe_crossfit_shrink": float(safe["shrink"]),
        })
    return oof.astype(np.float32), diag


def _native_detail_model(
    values: np.ndarray,
    known: np.ndarray,
    base: np.ndarray,
    features: list[np.ndarray],
    selected: list[int],
    scale: float,
    seed: int,
    max_samples: int = 150000,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not selected or np.count_nonzero(known) < 5000:
        return np.zeros_like(base, dtype=np.float32), {"applied": False, "reason": "Недостаточно данных"}
    rng = np.random.default_rng(seed)
    filled = _nearest_fill(values, known)
    low = gaussian_filter(filled, 5.0).astype(np.float32)
    target = ((values - low) / max(scale, 1.0e-6)).astype(np.float32)
    inside = distance_transform_edt(known)
    usable = known & (inside >= 12.0)
    idx_all = np.flatnonzero(usable.ravel())
    if idx_all.size < 2500:
        return np.zeros_like(base, dtype=np.float32), {"applied": False, "reason": "Нет внутренней области для проверки деталей"}
    chosen = selected[: min(12, len(selected))]
    arrays: list[np.ndarray] = []
    stats_rows: list[dict[str, float]] = []
    for j in chosen:
        arr = np.asarray(features[j], dtype=np.float32)
        med, fscale = _robust_stats(arr, known)
        z = _standardize(arr, (med, fscale))
        arrays.extend([
            (z - gaussian_filter(z, 2.0)).astype(np.float32),
            (gaussian_filter(z, 2.0) - gaussian_filter(z, 7.0)).astype(np.float32),
            np.gradient(z, axis=1).astype(np.float32),
            np.gradient(z, axis=0).astype(np.float32),
        ])
        stats_rows.append({"index": int(j), "median": med, "scale": fscale})
    bz = np.clip((base - np.median(base[known])) / max(scale, 1.0e-6), -5.0, 5.0).astype(np.float32)
    arrays.extend([
        np.gradient(bz, axis=1).astype(np.float32),
        np.gradient(bz, axis=0).astype(np.float32),
        (bz - gaussian_filter(bz, 4.0)).astype(np.float32),
    ])
    yy, xx = np.indices(values.shape, dtype=np.float32)
    xn = xx / max(values.shape[1] - 1, 1)
    yn = yy / max(values.shape[0] - 1, 1)
    arrays.extend([xn, yn])


    coords = np.argwhere(usable)
    cy, cx = np.median(coords, axis=0)
    sectors = ((np.arctan2(yy - cy, xx - cx) + 2.0 * np.pi) // (0.5 * np.pi)).astype(np.int8) % 4
    folds = []
    for sector in range(4):
        test = usable & (sectors == sector)
        train = usable & ~test
        if np.count_nonzero(test) >= 500 and np.count_nonzero(train) >= 2000:
            folds.append((train, test, f"detail_sector_{sector}"))
    if len(folds) < 2:
        return np.zeros_like(base, dtype=np.float32), {"applied": False, "reason": "Не удалось сформировать spatial detail folds"}

    candidates = {"detail_ridge": [], "detail_forest": []}
    truth_parts: list[np.ndarray] = []
    base_parts: list[np.ndarray] = []
    fold_parts: list[np.ndarray] = []
    for fi, (train_mask, test_mask, _name) in enumerate(folds):
        train_idx = np.flatnonzero(train_mask.ravel())
        test_idx = np.flatnonzero(test_mask.ravel())
        if train_idx.size > 60000:
            train_idx = rng.choice(train_idx, 60000, replace=False)
        if test_idx.size > 30000:
            test_idx = rng.choice(test_idx, 30000, replace=False)
        xtr = _matrix(arrays, train_idx)
        ytr = target.ravel()[train_idx]
        xte = _matrix(arrays, test_idx)
        ridge = Ridge(alpha=max(1.0, 0.025 * xtr.shape[1]))
        ridge.fit(xtr, ytr)
        detail_forest = ExtraTreesRegressor(
            n_estimators=36, max_depth=15, min_samples_leaf=28, max_features=0.72,
            n_jobs=-1, random_state=seed + fi,
        )
        detail_forest.fit(xtr, ytr)
        candidates["detail_ridge"].append(ridge.predict(xte).astype(np.float32))
        candidates["detail_forest"].append(detail_forest.predict(xte).astype(np.float32))
        emulated = np.asarray(base, dtype=np.float32).copy()
        canonical = _canonical_base(values, train_mask, seed + 300 + fi)
        emulated[test_mask] = canonical[test_mask]
        truth_parts.append(values.ravel()[test_idx])
        base_parts.append(emulated.ravel()[test_idx])
        fold_parts.append(np.full(test_idx.size, fi, dtype=np.int16))
    truth = np.concatenate(truth_parts)
    base_test = np.concatenate(base_parts)
    fold_id = np.concatenate(fold_parts)
    preds = {name: np.concatenate(parts) for name, parts in candidates.items()}
    expert_names = list(preds)
    pmat = np.column_stack([preds[n] for n in expert_names])
    target_resid = (truth - base_test) / max(scale, 1.0e-6)
    coef = _huber_nnls(pmat, target_resid)
    raw = base_test + np.float32(scale) * (pmat @ coef)
    base_metric = _metric(truth, base_test, scale)
    base_worst = max(_metric(truth[fold_id == f], base_test[fold_id == f], scale)["normalized_p80"] for f in np.unique(fold_id))
    choice = None
    for shrink in (1.0, 0.85, 0.70, 0.55, 0.40, 0.30, 0.20, 0.12, 0.08):
        pred = base_test + np.float32(shrink) * (raw - base_test)
        metric = _metric(truth, pred, scale)
        worst = max(_metric(truth[fold_id == f], pred[fold_id == f], scale)["normalized_p80"] for f in np.unique(fold_id))
        gain = (base_metric["normalized_p80"] - metric["normalized_p80"]) / max(base_metric["normalized_p80"], 1.0e-9)
        if gain >= 0.012 and metric["normalized_p95"] <= base_metric["normalized_p95"] * 1.01 and worst <= base_worst * 1.015:
            row = {"shrink": shrink, "metric": metric, "worst": worst, "gain": gain, "score": _score(metric, worst)}
            if choice is None or row["score"] < choice["score"]:
                choice = row
    if choice is None:
        return np.zeros_like(base, dtype=np.float32), {
            "applied": False, "reason": "Native detail transfer не прошёл spatial cross-fit",
            "base_validation": base_metric, "expert_weights": dict(zip(expert_names, coef.tolist())),
        }

    train_idx = idx_all
    if train_idx.size > max_samples:
        train_idx = rng.choice(train_idx, max_samples, replace=False)
    xtr = _matrix(arrays, train_idx)
    ytr = target.ravel()[train_idx]
    ridge = Ridge(alpha=max(1.0, 0.025 * xtr.shape[1]))
    ridge.fit(xtr, ytr)
    detail_forest = ExtraTreesRegressor(
        n_estimators=48, max_depth=16, min_samples_leaf=28, max_features=0.72,
        n_jobs=-1, random_state=seed + 97,
    )
    detail_forest.fit(xtr, ytr)
    models = [ridge, detail_forest]
    correction = np.zeros(values.size, dtype=np.float32)
    for start in range(0, values.size, 90000):
        idx = np.arange(start, min(values.size, start + 90000), dtype=np.int64)
        x = _matrix(arrays, idx)
        part = np.zeros(idx.size, dtype=np.float32)
        for c, model in zip(coef, models):
            if c > 1.0e-5:
                part += np.float32(c) * np.asarray(model.predict(x), dtype=np.float32)
        correction[start:start + idx.size] = part
    correction = correction.reshape(values.shape) * np.float32(scale * choice["shrink"])
    distance = distance_transform_edt(~known).astype(np.float32)
    d = distance[~known]
    q55, q85 = (float(np.percentile(d, 55.0)), float(np.percentile(d, 85.0))) if d.size else (1.0, 2.0)
    gate = distance_levels(distance,q55,q85,(1.,.72,.38))
    limit = max(0.018 * scale, float(np.percentile(np.abs(target[usable]) * scale, 99.0)) * 1.05)
    correction = np.clip(correction * gate, -limit, limit).astype(np.float32)
    correction[known] = 0.0
    return correction, {
        "applied": True,
        "validation_gain_percent": float(choice["gain"] * 100.0),
        "base_validation": base_metric,
        "refined_validation": choice["metric"],
        "base_worst_fold_normalized_p80": float(base_worst),
        "refined_worst_fold_normalized_p80": float(choice["worst"]),
        "safe_crossfit_shrink": float(choice["shrink"]),
        "expert_weights": {name: float(c) for name, c in zip(expert_names, coef) if c >= 1.0e-4},
        "selected_feature_indices": chosen,
        "correction_limit": float(limit),
    }


def full_stack_refine_surfaces(
    surface_values: list[np.ndarray],
    known_masks: list[np.ndarray],
    base_values: list[np.ndarray],
    feature_arrays: list[np.ndarray],
    feature_names: list[str],
    scales: list[float],
    surface_names: list[str],
    preferred_feature_indices: list[int] | None = None,
    seed: int = 70021,
    max_dim: int = 820,
    max_features_per_surface: int = 18,
    max_rows_per_fold: int = 22000,
    native_detail: bool = True,
    log_callback: Any | None = None,
) -> FullStackResult:
    def emit(message: str) -> None:
        if log_callback is not None:
            try:
                log_callback(message)
            except Exception:
                pass

    if not surface_values or not feature_arrays:
        return FullStackResult(base_values, {"applied": False, "reason": "Недостаточно поверхностей или трансформант"})
    shape = _coarse_shape(surface_values[0].shape, max_dim)
    work_values: list[np.ndarray] = []
    work_known: list[np.ndarray] = []
    work_bases: list[np.ndarray] = []
    for values, known, base in zip(surface_values, known_masks, base_values):
        v, k = _downsample_surface(values, known, shape)
        work_values.append(v)
        work_known.append(k)
        work_bases.append(_resize(base, shape, 1).astype(np.float32))
    known_count = np.sum(np.stack(work_known), axis=0)
    reference = known_count >= max(1, int(math.ceil(0.78 * len(work_known))))
    common = np.logical_and.reduce(work_known)
    if np.count_nonzero(common) < 5000:
        common = reference.copy()
    folds = _make_joint_folds(reference)
    train_folds = [f for f in folds if f.get("split") == "train"]
    valid_folds = [f for f in folds if f.get("split") == "valid"]
    if not train_folds or len(valid_folds) < 2:
        return FullStackResult(base_values, {"applied": False, "reason": "Не удалось сформировать nested spatial folds", "work_shape": list(shape)})

    work_features = [_downsample_feature(arr, shape) for arr in feature_arrays]
    preferred = [int(v) for v in (preferred_feature_indices or []) if 0 <= int(v) < len(feature_arrays)]
    per_surface_selected: list[list[int]] = []
    feature_rows: list[list[dict[str, Any]]] = []
    zfeature_cache: dict[int, tuple[np.ndarray, tuple[float, float]]] = {}
    for s, (values, known) in enumerate(zip(work_values, work_known)):
        emit(f"Full-stack: отбор признаков {s + 1}/{len(work_values)} — {surface_names[s]}")
        selected, rows = _select_surface_features(
            values, known, work_features, feature_names, preferred,
            max_features_per_surface, seed + 103 * s,
        )
        per_surface_selected.append(selected)
        feature_rows.append(rows)
        for j in selected:
            if j not in zfeature_cache:
                stats = _robust_stats(work_features[j], reference)
                zfeature_cache[j] = (_standardize(work_features[j], stats), stats)

    rng = np.random.default_rng(seed)
    surface_diags: list[dict[str, Any]] = []
    final_plans: list[dict[str, Any]] = []
    accepted_any = False

    for s, (name, scale) in enumerate(zip(surface_names, scales)):
        emit(f"Full-stack: nested spatial validation {s + 1}/{len(surface_names)} — {name}")
        selected = per_surface_selected[s]
        zfeatures = [zfeature_cache[j][0] for j in selected]
        base_stats = _robust_stats(work_bases[s], work_known[s])
        train_x_parts: list[np.ndarray] = []
        train_y_parts: list[np.ndarray] = []
        valid_rows: list[dict[str, Any]] = []

        for fi, fold in enumerate(train_folds):
            hidden = fold["hidden"] & work_known[s]
            train_mask = work_known[s] & ~fold["hidden"]
            if np.count_nonzero(hidden) < 300:
                continue
            canonical = _canonical_base(work_values[s], train_mask, seed + 1000 + 101 * fi + s)
            emulated = work_bases[s].copy()
            emulated[fold["hidden"]] = canonical[fold["hidden"]]
            other = []
            for j, (v, k, b) in enumerate(zip(work_values, work_known, work_bases)):
                if j == s:
                    continue
                tmask = k & ~fold["hidden"]
                c = _canonical_base(v, tmask, seed + 2000 + 73 * fi + j)
                e = b.copy(); e[fold["hidden"]] = c[fold["hidden"]]
                other.append(e)
            arrays = _design_arrays(emulated, train_mask, zfeatures, other, base_stats)
            idx = np.flatnonzero(hidden.ravel())
            if idx.size > max_rows_per_fold:
                idx = rng.choice(idx, max_rows_per_fold, replace=False)
            train_x_parts.append(_matrix(arrays, idx))
            train_y_parts.append(((work_values[s].ravel()[idx] - emulated.ravel()[idx]) / max(scale, 1.0e-6)).astype(np.float32))

        if not train_x_parts:
            surface_diags.append({"surface": name, "applied": False, "reason": "Нет обучающих псевдопропусков"})
            final_plans.append({})
            continue
        x_train = np.vstack(train_x_parts)
        y_train = np.concatenate(train_y_parts)
        if x_train.shape[0] > 70000:
            idx = rng.choice(x_train.shape[0], 70000, replace=False)
            x_train, y_train = x_train[idx], y_train[idx]
        models = _fit_experts(x_train, y_train, seed + 5000 + s)

        truth_parts: list[np.ndarray] = []
        base_parts: list[np.ndarray] = []
        fold_parts: list[np.ndarray] = []
        zone_parts: list[np.ndarray] = []
        expert_parts: dict[str, list[np.ndarray]] = {name: [] for name in models}
        for fi, fold in enumerate(valid_folds):
            hidden = fold["hidden"] & work_known[s]
            train_mask = work_known[s] & ~fold["hidden"]
            if np.count_nonzero(hidden) < 250:
                continue
            canonical = _canonical_base(work_values[s], train_mask, seed + 7000 + 101 * fi + s)
            emulated = work_bases[s].copy(); emulated[fold["hidden"]] = canonical[fold["hidden"]]
            other = []
            for j, (v, k, b) in enumerate(zip(work_values, work_known, work_bases)):
                if j == s:
                    continue
                tmask = k & ~fold["hidden"]
                c = _canonical_base(v, tmask, seed + 8000 + 73 * fi + j)
                e = b.copy(); e[fold["hidden"]] = c[fold["hidden"]]
                other.append(e)
            arrays = _design_arrays(emulated, train_mask, zfeatures, other, base_stats)
            idx = np.flatnonzero(hidden.ravel())
            x = _matrix(arrays, idx)
            predictions = _predict_experts(models, x)
            truth_parts.append(work_values[s].ravel()[idx])
            base_parts.append(emulated.ravel()[idx])
            fold_parts.append(np.full(idx.size, fi, dtype=np.int16))
            zones = _zone_masks(train_mask, hidden)
            zid = np.full(idx.size, 2, dtype=np.int8)
            flat_hidden = np.flatnonzero(hidden.ravel())
            lookup = {int(v): pos for pos, v in enumerate(flat_hidden)}
            for zi, zname in enumerate(("near", "middle", "far")):
                for v in np.flatnonzero(zones[zname].ravel()):
                    pos = lookup.get(int(v))
                    if pos is not None:
                        zid[pos] = zi
            zone_parts.append(zid)
            for model_name, pred in predictions.items():
                expert_parts[model_name].append(pred)
            valid_rows.append({"fold": fold["name"], "samples": int(idx.size)})
        if len(truth_parts) < 2:
            surface_diags.append({"surface": name, "applied": False, "reason": "Недостаточно независимых validation folds"})
            final_plans.append({})
            continue
        truth = np.concatenate(truth_parts)
        base_test = np.concatenate(base_parts)
        fold_id = np.concatenate(fold_parts)
        zone_id = np.concatenate(zone_parts)
        expert_predictions = {k: np.concatenate(v) for k, v in expert_parts.items()}
        _oof, diag = _fit_crossfit_stack(truth, base_test, fold_id, zone_id, expert_predictions, scale)
        diag.update({
            "surface": name,
            "method": "nested_spatial_super_learner",
            "selected_feature_indices": selected,
            "selected_features": [feature_names[j] for j in selected],
            "feature_selection": feature_rows[s],
            "validation_folds": valid_rows,
        })
        accepted = bool(diag.get("applied"))
        accepted_any |= accepted
        surface_diags.append(diag)
        final_plans.append({
            "weights": diag.get("zone_weights", {}),
            "shrink": float(diag.get("safe_crossfit_shrink", 0.0)),
            "accepted": accepted,
            "models": models,
            "selected": selected,
            "zfeatures": zfeatures,
            "base_stats": base_stats,
        })

    stack_accepted_any = bool(accepted_any)

    outputs: list[np.ndarray] = []
    detail_diags: list[dict[str, Any]] = []
    for s, (values, known, base, scale, diag, plan) in enumerate(zip(
        surface_values, known_masks, base_values, scales, surface_diags, final_plans
    )):
        emit(f"Full-stack: финальное обучение и сетка 100 м {s + 1}/{len(surface_values)} — {surface_names[s]}")
        stack_applied = bool(plan.get("accepted"))
        selected = plan.get("selected", per_surface_selected[s])
        if not stack_applied:
            candidate = np.asarray(base, dtype=np.float32).copy()
            detail_diag: dict[str, Any] = {"applied": False}
            if native_detail:
                detail_corr, detail_diag = _native_detail_model(
                    values, known, candidate, feature_arrays, selected, scale,
                    seed + 19000 + s,
                )
                if detail_diag.get("applied"):
                    candidate = (candidate + detail_corr).astype(np.float32)
                    candidate[known] = values[known]
                    diag["applied"] = True
                    diag["method"] = "native_laplacian_detail_transfer"
                    diag["validation_gain_percent"] = float(detail_diag.get("validation_gain_percent", 0.0))
                    diag["base_validation"] = detail_diag.get("base_validation", diag.get("base_validation", {}))
                    diag["refined_validation"] = detail_diag.get("refined_validation", diag.get("refined_validation", {}))
                    diag["base_worst_fold_normalized_p80"] = detail_diag.get("base_worst_fold_normalized_p80", diag.get("base_worst_fold_normalized_p80"))
                    diag["refined_worst_fold_normalized_p80"] = detail_diag.get("refined_worst_fold_normalized_p80", diag.get("refined_worst_fold_normalized_p80"))
                    diag["safe_crossfit_shrink"] = float(detail_diag.get("safe_crossfit_shrink", 0.0))
            diag["native_detail_transfer"] = detail_diag
            outputs.append(candidate)
            detail_diags.append(detail_diag)
            continue

        selected = plan["selected"]
        zfeatures = plan["zfeatures"]
        base_stats = plan["base_stats"]
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        for fi, fold in enumerate(folds):
            hidden = fold["hidden"] & work_known[s]
            train_mask = work_known[s] & ~fold["hidden"]
            if np.count_nonzero(hidden) < 250:
                continue
            canonical = _canonical_base(work_values[s], train_mask, seed + 12000 + 101 * fi + s)
            emulated = work_bases[s].copy(); emulated[fold["hidden"]] = canonical[fold["hidden"]]
            other = []
            for j, (v, k, b) in enumerate(zip(work_values, work_known, work_bases)):
                if j == s:
                    continue
                tmask = k & ~fold["hidden"]
                c = _canonical_base(v, tmask, seed + 13000 + 73 * fi + j)
                e = b.copy(); e[fold["hidden"]] = c[fold["hidden"]]
                other.append(e)
            arrays = _design_arrays(emulated, train_mask, zfeatures, other, base_stats)
            idx = np.flatnonzero(hidden.ravel())
            if idx.size > max_rows_per_fold:
                idx = rng.choice(idx, max_rows_per_fold, replace=False)
            x_parts.append(_matrix(arrays, idx))
            y_parts.append(((work_values[s].ravel()[idx] - emulated.ravel()[idx]) / max(scale, 1.0e-6)).astype(np.float32))
        x_all = np.vstack(x_parts); y_all = np.concatenate(y_parts)
        if x_all.shape[0] > 90000:
            idx = rng.choice(x_all.shape[0], 90000, replace=False)
            x_all, y_all = x_all[idx], y_all[idx]
        models = _fit_experts(x_all, y_all, seed + 14000 + s)
        other = [b for j, b in enumerate(work_bases) if j != s]
        arrays = _design_arrays(work_bases[s], work_known[s], zfeatures, other, base_stats)
        n = work_bases[s].size
        pred_store = {name: np.empty(n, dtype=np.float32) for name in models}
        for start in range(0, n, 65000):
            idx = np.arange(start, min(n, start + 65000), dtype=np.int64)
            predictions = _predict_experts(models, _matrix(arrays, idx))
            for model_name, pred in predictions.items():
                pred_store[model_name][start:start + idx.size] = pred
        distance = distance_transform_edt(~work_known[s]).astype(np.float32)
        d = distance[~work_known[s]]
        q50, q80 = (float(np.percentile(d, 50.0)), float(np.percentile(d, 80.0))) if d.size else (1.0, 2.0)
        zones = distance_weights(distance,q50,q80)
        work_corr = np.zeros(shape, dtype=np.float32)
        for zname, zmask in zones.items():
            weights = plan["weights"].get(zname, {})
            corr = np.zeros(shape, dtype=np.float32)
            for model_name, weight in weights.items():
                if model_name in pred_store:
                    corr += np.float32(weight) * pred_store[model_name].reshape(shape)
            work_corr += zmask * np.float32(scale * plan["shrink"]) * corr
        native_corr = _resize(work_corr, values.shape, 1).astype(np.float32)
        native_corr = gaussian_filter(native_corr, 0.45).astype(np.float32)
        limit = max(0.035 * scale, float(np.percentile(np.abs(y_all) * scale, 99.2)) * 1.08)
        native_corr = np.clip(native_corr, -limit, limit)
        candidate = (base + native_corr).astype(np.float32)
        candidate[known] = values[known]

        detail_diag: dict[str, Any] = {"applied": False}
        if native_detail:
            detail_corr, detail_diag = _native_detail_model(
                values, known, candidate, feature_arrays, selected, scale,
                seed + 19000 + s,
            )
            if detail_diag.get("applied"):
                candidate = (candidate + detail_corr).astype(np.float32)
                candidate[known] = values[known]
        outputs.append(candidate)
        diag["native_correction_p80"] = float(np.percentile(np.abs(native_corr[~known]), 80.0)) if np.any(~known) else 0.0
        diag["native_correction_p95"] = float(np.percentile(np.abs(native_corr[~known]), 95.0)) if np.any(~known) else 0.0
        diag["native_correction_limit"] = float(limit)
        diag["native_detail_transfer"] = detail_diag
        detail_diags.append(detail_diag)

    final_applied = any(bool(row.get("applied")) for row in surface_diags)
    return FullStackResult(outputs, {
        "applied": bool(final_applied),
        "reason": None if final_applied else "Ни Super Learner, ни native detail transfer не прошли spatial gate",
        "method": "nested_spatial_super_learner_analog_rff_native_laplacian",
        "work_shape": list(shape),
        "available_experts": ["stack_ridge", "stack_rff", "stack_forest", "stack_analog", "stack_regression_kriging"],
        "stacking": {
            "method": "nested_spatial_crossfit_huber_nonnegative_super_learner",
            "medium_stack_any_accepted": bool(stack_accepted_any),
            "zone_specific": True,
            "safe_shrink": True,
        },
        "native_detail_transfer": {
            "method": "cross_validated_laplacian_pyramid_detail_transfer",
            "enabled": bool(native_detail),
        },
        "surfaces": surface_diags,
    })


def self_test() -> dict[str, Any]:
    ny, nx = 76, 98
    yy, xx = np.indices((ny, nx), dtype=np.float32)
    xn = xx / float(nx - 1); yn = yy / float(ny - 1)
    f1 = np.sin(3.4 * np.pi * xn) * np.cos(2.1 * np.pi * yn)
    f2 = np.exp(-((xn - 0.68) ** 2 + (yn - 0.38) ** 2) / 0.018)
    f3 = np.sin(12.0 * np.pi * (xn + 0.16 * yn))
    f4 = np.cos(7.0 * np.pi * yn) * np.sin(5.0 * np.pi * xn)
    truths = [
        (-600.0 - 520.0 * i - 380.0 * xn + 130.0 * yn + (150 + 18 * i) * f1 + (95 - 6 * i) * f2 + 38.0 * f3 + 24.0 * f4).astype(np.float32)
        for i in range(3)
    ]
    boundary = 0.57 + 0.06 * np.sin(2.0 * np.pi * yn)
    known = xn <= boundary
    values = [np.where(known, t, np.nan).astype(np.float32) for t in truths]
    knowns = [known.copy() for _ in truths]
    bases = [_canonical_base(v, known, 80 + i) for i, v in enumerate(values)]
    features = [f1.astype(np.float32), f2.astype(np.float32), f3.astype(np.float32), f4.astype(np.float32), xn.astype(np.float32), yn.astype(np.float32)]
    scales = [float(np.percentile(t[known], 95) - np.percentile(t[known], 5)) for t in truths]
    result = full_stack_refine_surfaces(
        values, knowns, bases, features, [f"feature_{i}" for i in range(len(features))],
        scales, [f"surface_{i}" for i in range(3)], list(range(len(features))),
        seed=61, max_dim=98, max_features_per_surface=5, max_rows_per_fold=2200,
        native_detail=False,
    )
    rows = []
    for i, (truth, base, refined) in enumerate(zip(truths, bases, result.values)):
        before = _metric(truth[~known], base[~known], scales[i])
        after = _metric(truth[~known], refined[~known], scales[i])
        rows.append({"surface": i, "before": before["normalized_p80"], "after": after["normalized_p80"]})
    preserved = all(np.array_equal(out[known], truth[known]) for out, truth in zip(result.values, truths))
    payload = {"applied": result.diagnostics.get("applied"), "known_preserved": preserved, "rows": rows}
    if not preserved:
        raise AssertionError("Known cells changed")
    print(__import__("json").dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return payload


if __name__ == "__main__":
    self_test()
