from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from .joint_surface_refiner import (
    _canonical_base,
    _coarse_shape,
    _downsample_feature,
    _downsample_surface,
    _make_joint_folds,
    _metric,
    _nearest_fill,
    _resize,
    _trend_fill,
)
from .full_stack_refiner import _feature_family, _select_surface_features


@dataclass
class IntegratedFinalResult:
    values: list[np.ndarray]
    diagnostics: dict[str, Any]


def _independent_base(values: np.ndarray, train: np.ndarray, seed: int) -> np.ndarray:


    filled = _nearest_fill(values, train).astype(np.float32)
    trend2 = _trend_fill(values, train, 2, seed, preserve_known=False)
    trend3 = _trend_fill(values, train, 3, seed + 19, preserve_known=False)
    smooth = gaussian_filter(filled, sigma=10.0, mode="nearest").astype(np.float32)
    very_smooth = gaussian_filter(filled, sigma=24.0, mode="nearest").astype(np.float32)
    return (0.34 * trend2 + 0.16 * trend3 + 0.34 * smooth + 0.16 * very_smooth).astype(np.float32)

def _mask_hash(mask: np.ndarray) -> str:
    packed = np.packbits(np.asarray(mask, dtype=np.uint8).ravel())
    return hashlib.sha256(packed.tobytes()).hexdigest()[:20]


def _robust_stats(array: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    values = np.asarray(array, dtype=np.float64)
    sample = values[mask] if mask is not None else values[np.isfinite(values)]
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        return 0.0, 1.0
    med = float(np.median(sample))
    q05, q95 = np.percentile(sample, [5.0, 95.0])
    scale = float(q95 - q05)
    if not math.isfinite(scale) or scale < 1.0e-8:
        scale = float(np.std(sample))
    return med, max(scale, 1.0e-6)


def _standardize(array: np.ndarray, stats: tuple[float, float]) -> np.ndarray:
    med, scale = stats
    return np.clip((np.asarray(array, dtype=np.float32) - med) / scale, -7.0, 7.0).astype(np.float32)


def _feature_guided_residual(
    residual: np.ndarray,
    train: np.ndarray,
    guides: list[np.ndarray],
) -> np.ndarray:


    residual = np.asarray(residual, dtype=np.float32)
    train_f = train.astype(np.float32)
    numerator = residual * train_f
    multi: list[np.ndarray] = []
    for sigma in (3.0, 9.0, 24.0):
        num = gaussian_filter(numerator, sigma=sigma, mode="nearest")
        den = gaussian_filter(train_f, sigma=sigma, mode="nearest")
        multi.append((num / np.maximum(den, 1.0e-4)).astype(np.float32))
    out = (0.52 * multi[0] + 0.31 * multi[1] + 0.17 * multi[2]).astype(np.float32)
    if guides:
        edge = np.zeros_like(out, dtype=np.float32)
        for guide in guides[:4]:
            gy, gx = np.gradient(np.asarray(guide, dtype=np.float32))
            scale = max(float(np.percentile(np.hypot(gx, gy), 85.0)), 1.0e-6)
            edge += np.clip(np.hypot(gx, gy) / scale, 0.0, 3.0).astype(np.float32)
        edge /= max(1, min(4, len(guides)))
        gate = np.exp(-0.55 * edge).astype(np.float32)
        out *= (0.35 + 0.65 * gate)
    out[train] = residual[train]
    return out


def _base_design_arrays(
    base: np.ndarray,
    train: np.ndarray,
    selected_features: list[np.ndarray],
    other_bases: list[np.ndarray],
) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    ny, nx = base.shape
    yy, xx = np.indices(base.shape, dtype=np.float32)
    arrays: list[np.ndarray] = [
        xx / max(nx - 1, 1),
        yy / max(ny - 1, 1),
    ]
    distance, indices = distance_transform_edt(~train, return_indices=True)
    norm = np.maximum(distance.astype(np.float32), 1.0)
    arrays.extend([
        np.clip(distance / max(float(np.percentile(distance[~train], 90.0)) if np.any(~train) else 1.0, 1.0), 0.0, 3.0),
        (indices[1].astype(np.float32) - xx) / norm,
        (indices[0].astype(np.float32) - yy) / norm,
    ])
    base_stats = _robust_stats(base, train)
    arrays.append(_standardize(base, base_stats))
    by, bx = np.gradient(base.astype(np.float32))
    bx_stats = _robust_stats(bx, train)
    by_stats = _robust_stats(by, train)
    arrays.extend([_standardize(bx, bx_stats), _standardize(by, by_stats)])
    stats: list[tuple[float, float]] = []
    for feature in selected_features:
        st = _robust_stats(feature, train)
        stats.append(st)
        arrays.append(_standardize(feature, st))
    for other in other_bases[:4]:
        st = _robust_stats(other, train)
        arrays.append(_standardize(other, st))
    return arrays, stats


def _matrix(arrays: list[np.ndarray], indices: np.ndarray) -> np.ndarray:
    return np.column_stack([np.asarray(a, dtype=np.float32).ravel()[indices] for a in arrays]).astype(np.float32)


def _sample_indices(mask: np.ndarray, maximum: int, rng: np.random.Generator) -> np.ndarray:
    indices = np.flatnonzero(mask.ravel())
    if indices.size > maximum:
        indices = rng.choice(indices, maximum, replace=False)
    return np.asarray(indices, dtype=np.int64)


def _fit_surface_experts(
    values: np.ndarray,
    train: np.ndarray,
    base: np.ndarray,
    selected_features: list[np.ndarray],
    other_bases: list[np.ndarray],
    scale: float,
    seed: int,
    max_rows: int,
) -> tuple[dict[str, Any], list[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    arrays, _ = _base_design_arrays(base, train, selected_features, other_bases)
    train_idx = _sample_indices(train, max_rows, rng)
    target = ((values.ravel()[train_idx] - base.ravel()[train_idx]) / max(scale, 1.0e-6)).astype(np.float32)
    x = _matrix(arrays, train_idx)
    ridge = Ridge(alpha=max(1.0, 0.035 * x.shape[1]))
    ridge.fit(x, target)
    forest = ExtraTreesRegressor(
        n_estimators=32,
        max_depth=16,
        min_samples_leaf=24,
        max_features=0.72,
        n_jobs=-1,
        random_state=seed + 13,
    )
    forest.fit(x, target)
    residual = np.zeros_like(values, dtype=np.float32)
    residual[train] = values[train] - base[train]
    spatial = _feature_guided_residual(residual, train, selected_features) / np.float32(max(scale, 1.0e-6))
    return {"ridge": ridge, "forest": forest}, arrays, spatial


def _predict_surface_experts(
    models: dict[str, Any],
    arrays: list[np.ndarray],
    spatial: np.ndarray,
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    x = _matrix(arrays, indices)
    return {
        "ridge": np.asarray(models["ridge"].predict(x), dtype=np.float32),
        "forest": np.asarray(models["forest"].predict(x), dtype=np.float32),
        "spatial_residual": np.asarray(spatial, dtype=np.float32).ravel()[indices],
    }


def _fit_latent_coregionalization(
    values: list[np.ndarray],
    train_masks: list[np.ndarray],
    bases: list[np.ndarray],
    feature_arrays: list[np.ndarray],
    selected_indices: list[int],
    scales: list[float],
    seed: int,
    max_rows: int,
) -> dict[str, Any] | None:
    common = np.logical_and.reduce(train_masks)
    count = int(np.count_nonzero(common))
    if count < max(2500, 400 * len(values)):
        return None
    rng = np.random.default_rng(seed)
    idx = _sample_indices(common, max_rows, rng)
    ny, nx = values[0].shape
    yy, xx = np.indices(values[0].shape, dtype=np.float32)
    columns: list[np.ndarray] = [xx / max(nx - 1, 1), yy / max(ny - 1, 1)]
    feature_stats: list[tuple[float, float]] = []
    for fi in selected_indices:
        st = _robust_stats(feature_arrays[fi], common)
        feature_stats.append(st)
        columns.append(_standardize(feature_arrays[fi], st))

    for base, train in zip(bases, train_masks):
        columns.append(_standardize(base, _robust_stats(base, train)))
    x = _matrix(columns, idx)
    y = np.column_stack([
        (values[s].ravel()[idx] - bases[s].ravel()[idx]) / max(scales[s], 1.0e-6)
        for s in range(len(values))
    ]).astype(np.float64)
    center = np.median(y, axis=0)
    yc = y - center
    try:
        _u, _sv, vt = np.linalg.svd(yc, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    rank = min(4, len(values), vt.shape[0])
    components = vt[:rank].astype(np.float32)
    latent = yc @ components.T
    model = Ridge(alpha=max(1.0, 0.04 * x.shape[1]))
    model.fit(x, latent)
    return {
        "model": model,
        "columns": columns,
        "components": components,
        "center": center.astype(np.float32),
    }


def _predict_latent(model: dict[str, Any] | None, indices: np.ndarray) -> np.ndarray | None:
    if model is None:
        return None
    x = _matrix(model["columns"], indices)
    latent = np.asarray(model["model"].predict(x), dtype=np.float32)
    # sklearn returns a 1-D vector for a single-output Ridge model.
    # Keep a stable (n_samples, n_latent) shape so one-surface projects
    # do not fail in matrix multiplication.
    if latent.ndim == 1:
        latent = latent[:, None]
    components = np.asarray(model["components"], dtype=np.float32)
    center = np.asarray(model["center"], dtype=np.float32)
    return latent @ components + center


def _stratigraphic_order(values: list[np.ndarray], masks: list[np.ndarray]) -> list[int]:
    medians: list[tuple[float, int]] = []
    for i, (array, mask) in enumerate(zip(values, masks)):
        sample = np.asarray(array[mask], dtype=np.float64)
        medians.append((float(np.median(sample)) if sample.size else float(i), i))
    medians.sort(key=lambda row: row[0])
    return [i for _m, i in medians]


def _fit_thickness_models(
    values: list[np.ndarray],
    train_masks: list[np.ndarray],
    bases: list[np.ndarray],
    feature_arrays: list[np.ndarray],
    selected_indices: list[int],
    scales: list[float],
    seed: int,
    max_rows: int,
) -> dict[str, Any] | None:
    if len(values) < 2:
        return None
    order = _stratigraphic_order(values, train_masks)
    ny, nx = values[0].shape
    yy, xx = np.indices(values[0].shape, dtype=np.float32)
    models: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for position in range(len(order) - 1):
        a, b = order[position], order[position + 1]
        overlap = train_masks[a] & train_masks[b]
        if np.count_nonzero(overlap) < 2200:
            models.append({"active": False, "a": a, "b": b})
            continue
        gap = values[b] - values[a]
        base_gap = bases[b] - bases[a]
        finite_gap = gap[overlap]
        positive_fraction = float(np.mean(finite_gap > 0))
        sign = 1.0 if positive_fraction >= 0.5 else -1.0
        signed = sign * finite_gap
        good = signed > np.percentile(signed, 0.5)
        if float(np.mean(good)) < 0.80:
            models.append({"active": False, "a": a, "b": b})
            continue
        idx = _sample_indices(overlap, max_rows, rng)
        columns: list[np.ndarray] = [xx / max(nx - 1, 1), yy / max(ny - 1, 1)]
        for fi in selected_indices:
            columns.append(_standardize(feature_arrays[fi], _robust_stats(feature_arrays[fi], overlap)))
        columns.extend([
            _standardize(bases[a], _robust_stats(bases[a], train_masks[a])),
            _standardize(bases[b], _robust_stats(bases[b], train_masks[b])),
            _standardize(base_gap, _robust_stats(base_gap, overlap)),
        ])
        x = _matrix(columns, idx)
        gap_scale = max(float(np.percentile(np.abs(finite_gap - np.median(finite_gap)), 90.0)), 0.05 * max(scales[a], scales[b]), 1.0e-6)
        target = ((gap.ravel()[idx] - base_gap.ravel()[idx]) / gap_scale).astype(np.float32)
        model = Ridge(alpha=max(1.0, 0.045 * x.shape[1]))
        model.fit(x, target)
        lo, hi = np.percentile(sign * finite_gap, [1.0, 99.0])
        models.append({
            "active": True,
            "a": a,
            "b": b,
            "model": model,
            "columns": columns,
            "base_gap": base_gap,
            "gap_scale": gap_scale,
            "sign": sign,
            "min_gap": max(0.0, float(lo) * 0.30),
            "max_gap": max(float(hi) * 1.25, float(lo) + 1.0e-6),
        })
    if not any(m.get("active") for m in models):
        return None
    return {"order": order, "models": models}


def _predict_thickness(
    model: dict[str, Any] | None,
    bases: list[np.ndarray],
    indices: np.ndarray,
) -> np.ndarray | None:
    if model is None:
        return None
    n = indices.size
    s_count = len(bases)
    prediction = np.column_stack([base.ravel()[indices] for base in bases]).astype(np.float32)
    for row in model["models"]:
        if not row.get("active"):
            continue
        x = _matrix(row["columns"], indices)
        correction = np.asarray(row["model"].predict(x), dtype=np.float32) * np.float32(row["gap_scale"])
        base_gap = np.asarray(row["base_gap"], dtype=np.float32).ravel()[indices]
        signed_gap = np.float32(row["sign"]) * (base_gap + correction)
        signed_gap = np.clip(signed_gap, float(row["min_gap"]), float(row["max_gap"]))
        a, b = int(row["a"]), int(row["b"])
        desired_b = prediction[:, a] + np.float32(row["sign"]) * signed_gap

        prediction[:, b] = 0.58 * prediction[:, b] + 0.42 * desired_b
    return prediction


def _fit_simplex(corrections: np.ndarray, target: np.ndarray) -> np.ndarray:

    if corrections.shape[0] < max(80, 10 * corrections.shape[1]):
        weights = np.zeros(corrections.shape[1] + 1, dtype=np.float64)
        weights[-1] = 1.0
        return weights
    x = np.asarray(corrections, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)

    x_aug = np.column_stack([x, np.zeros(x.shape[0], dtype=np.float64)])
    sample_weights = np.ones(y.size, dtype=np.float64)
    coef = np.zeros(x_aug.shape[1], dtype=np.float64)
    coef[-1] = 1.0
    for _ in range(4):
        wx = x_aug * np.sqrt(sample_weights)[:, None]
        wy = y * np.sqrt(sample_weights)
        reg = 0.035
        aug_x = np.vstack([wx, math.sqrt(reg) * np.eye(x_aug.shape[1])])
        aug_y = np.concatenate([wy, np.zeros(x_aug.shape[1])])
        coef, _ = nnls(aug_x, aug_y)
        total = float(np.sum(coef))
        if total <= 1.0e-12:
            coef[:] = 0.0
            coef[-1] = 1.0
        else:
            coef /= total
        residual = y - x_aug @ coef
        delta = max(float(np.percentile(np.abs(residual), 65.0)), 0.03)
        sample_weights = np.minimum(1.0, delta / np.maximum(np.abs(residual), 1.0e-6))
    return coef


def _metric_score(metric: dict[str, float], worst: float) -> float:
    return (
        float(metric["normalized_p80"])
        + 0.28 * float(metric["normalized_p95"])
        + 0.22 * float(worst)
        + 0.10 * max(0.0, 0.55 - float(metric.get("r2", 0.0)))
        + 0.04 * abs(float(metric.get("bias", 0.0))) / max(float(metric.get("p80", 1.0)), 1.0)
    )


def _fit_nested_stack(
    truth: np.ndarray,
    base: np.ndarray,
    fold_ids: np.ndarray,
    zone_ids: np.ndarray,
    expert_corrections: dict[str, np.ndarray],
    scale: float,
    zone_partition: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, float]], float, np.ndarray, dict[str, Any]]:
    names = list(expert_corrections)
    matrix = np.column_stack([expert_corrections[name] for name in names]).astype(np.float64)
    target = ((truth - base) / max(scale, 1.0e-6)).astype(np.float64)
    oof_corr = np.zeros_like(target, dtype=np.float64)
    zone_names = {0: "near", 1: "middle", 2: "far"}
    unique_folds = np.unique(fold_ids)
    for held in unique_folds:
        for zid, zname in zone_names.items():
            test = (fold_ids == held) if zone_partition is not None else (fold_ids == held) & (zone_ids == zid)
            if not np.any(test):
                continue
            train = (fold_ids != held) & (zone_ids == zid)
            if np.count_nonzero(train) < max(150, 10 * matrix.shape[1]):
                train = fold_ids != held
            weights = _fit_simplex(matrix[train], target[train])
            if zone_partition is None:
                oof_corr[test] = matrix[test] @ weights[:-1]
            else:
                oof_corr[test] += zone_partition[test,zid] * (matrix[test] @ weights[:-1])
    final_weights: dict[str, dict[str, float]] = {}
    for zid, zname in zone_names.items():
        select = zone_ids == zid
        weights = _fit_simplex(matrix[select], target[select]) if np.count_nonzero(select) >= 150 else np.r_[np.zeros(matrix.shape[1]), 1.0]
        row = {name: float(value) for name, value in zip(names, weights[:-1]) if value >= 1.0e-4}
        row["no_change"] = float(weights[-1])
        final_weights[zname] = row

    base_metric = _metric(truth, base, scale)
    base_worst = max(_metric(truth[fold_ids == f], base[fold_ids == f], scale)["normalized_p80"] for f in unique_folds)
    safe: dict[str, Any] | None = None
    trials: list[dict[str, float]] = []
    for alpha in (1.0, 0.90, 0.80, 0.70, 0.60, 0.52, 0.44, 0.36, 0.30, 0.24, 0.18, 0.12, 0.08, 0.05):
        pred = base + np.float32(alpha * scale) * oof_corr.astype(np.float32)
        metric = _metric(truth, pred, scale)
        worst = max(_metric(truth[fold_ids == f], pred[fold_ids == f], scale)["normalized_p80"] for f in unique_folds)
        gain = (base_metric["normalized_p80"] - metric["normalized_p80"]) / max(base_metric["normalized_p80"], 1.0e-9)
        tail_ok = metric["normalized_p95"] <= base_metric["normalized_p95"] * 1.005
        worst_ok = worst <= base_worst * 1.008
        r2_ok = metric["r2"] >= base_metric["r2"] - 0.005


        strong_balanced = (
            gain >= 0.040
            and metric["normalized_p95"] <= base_metric["normalized_p95"] * 0.995
            and worst <= base_worst * 1.025
            and metric["r2"] >= base_metric["r2"] - 0.015
        )
        trials.append({"alpha": float(alpha), "gain": float(gain), "p80": float(metric["normalized_p80"]), "p95": float(metric["normalized_p95"]), "worst": float(worst), "r2": float(metric["r2"])})
        if (gain >= 0.025 and tail_ok and worst_ok and r2_ok) or strong_balanced:
            candidate = {
                "alpha": float(alpha),
                "metric": metric,
                "worst": float(worst),
                "gain": float(gain),
                "score": float(_metric_score(metric, worst) + 0.001 * alpha),
            }
            if safe is None or candidate["score"] < safe["score"]:
                safe = candidate
    if safe is None:
        return final_weights, 0.0, np.zeros_like(oof_corr, dtype=np.float32), {
            "applied": False,
            "validation_gain_percent": 0.0,
            "base_validation": base_metric,
            "refined_validation": base_metric,
            "base_worst_fold_normalized_p80": float(base_worst),
            "refined_worst_fold_normalized_p80": float(base_worst),
            "reason": "Единый locked benchmark не подтвердил улучшение",
            "alpha_trials": trials,
        }
    refined = base + np.float32(safe["alpha"] * scale) * oof_corr.astype(np.float32)
    return final_weights, float(safe["alpha"]), oof_corr.astype(np.float32), {
        "applied": True,
        "validation_gain_percent": float(100.0 * safe["gain"]),
        "base_validation": base_metric,
        "refined_validation": safe["metric"],
        "base_worst_fold_normalized_p80": float(base_worst),
        "refined_worst_fold_normalized_p80": float(safe["worst"]),
        "safe_alpha": float(safe["alpha"]),
        "alpha_trials": trials,
        "locked_prediction_checksum": hashlib.sha256(np.asarray(refined, dtype=np.float32).tobytes()).hexdigest()[:20],
    }


def _target_like_fold(reference_known: np.ndarray, features: list[np.ndarray]) -> dict[str, Any] | None:
    if not features or not np.any(~reference_known):
        return None
    inside = distance_transform_edt(reference_known)
    eligible = reference_known & (inside >= max(6.0, float(np.percentile(inside[reference_known], 18.0))))
    if np.count_nonzero(eligible) < 1200:
        return None
    scores = np.zeros(reference_known.shape, dtype=np.float32)
    used = 0
    target = ~reference_known
    for feature in features[:8]:
        med_t = float(np.median(feature[target])) if np.any(target) else 0.0
        scale_t = max(float(np.percentile(np.abs(feature[target] - med_t), 75.0)) if np.any(target) else 1.0, 1.0e-6)
        scores += np.abs((feature - med_t) / scale_t).astype(np.float32)
        used += 1
    if used == 0:
        return None
    scores /= used
    threshold = float(np.percentile(scores[eligible], 14.0))
    hidden = eligible & (scores <= threshold)

    density = gaussian_filter(hidden.astype(np.float32), 6.0)
    hidden = eligible & (density >= np.percentile(density[eligible], 72.0))
    if np.count_nonzero(hidden) < 600:
        return None
    train = reference_known & ~hidden
    return {
        "name": "locked_target_like",
        "kind": "feature_space_target_like",
        "split": "valid",
        "hidden": hidden,
        "train": train,
        "depth": float(np.median(inside[hidden])),
    }


def integrated_finalize_surfaces(
    surface_values: list[np.ndarray],
    known_masks: list[np.ndarray],
    champion_values: list[np.ndarray],
    feature_arrays: list[np.ndarray],
    feature_names: list[str],
    scales: list[float],
    surface_names: list[str],
    preferred_feature_rows: list[list[int]] | None = None,
    seed: int = 91021,
    max_dim: int = 680,
    max_features_per_surface: int = 18,
    max_rows_per_fold: int = 18000,
    log_callback: Callable[[str], None] | None = None,
) -> IntegratedFinalResult:
    def emit(message: str) -> None:
        if log_callback is not None:
            try:
                log_callback(message)
            except Exception:
                pass

    if not surface_values or not champion_values:
        return IntegratedFinalResult(champion_values, {"applied": False, "reason": "Нет поверхностей"})
    if not feature_arrays:
        return IntegratedFinalResult(champion_values, {"applied": False, "reason": "Нет трансформант"})

    shape = _coarse_shape(surface_values[0].shape, max_dim)
    values: list[np.ndarray] = []
    known: list[np.ndarray] = []
    champion: list[np.ndarray] = []
    for raw, mask, current in zip(surface_values, known_masks, champion_values):
        v, m = _downsample_surface(raw, mask, shape)
        values.append(v)
        known.append(m)
        champion.append(_resize(current, shape, 1).astype(np.float32))
    features = [_downsample_feature(feature, shape) for feature in feature_arrays]
    preferred_feature_rows = preferred_feature_rows or [[] for _ in values]

    selected_rows: list[list[int]] = []
    feature_rankings: list[list[dict[str, Any]]] = []
    for s in range(len(values)):
        selected, ranking = _select_surface_features(
            values[s], known[s], features, feature_names,
            preferred_feature_rows[s] if s < len(preferred_feature_rows) else [],
            min(max_features_per_surface, len(features)), seed + 97 * s,
        )
        selected_rows.append(selected)
        feature_rankings.append(ranking)


    counts: dict[int, float] = {}
    for ranking in feature_rankings:
        for rank, row in enumerate(ranking[: max_features_per_surface]):
            idx = int(row["index"])
            counts[idx] = counts.get(idx, 0.0) + float(row.get("score", 0.0)) / (1.0 + 0.10 * rank)
    global_selected = [idx for idx, _score_value in sorted(counts.items(), key=lambda item: item[1], reverse=True)[: min(24, len(features))]]

    reference_known = np.sum(np.stack(known, axis=0), axis=0) >= max(1, int(math.ceil(0.60 * len(known))))
    folds = _make_joint_folds(reference_known)
    target_fold = _target_like_fold(reference_known, [features[i] for i in global_selected])
    if target_fold is not None:
        folds.append(target_fold)

    locked_folds = [row for row in folds if np.count_nonzero(row["hidden"]) >= 500][:4]
    if len(locked_folds) < 3:
        return IntegratedFinalResult(champion_values, {"applied": False, "reason": "Не удалось сформировать locked benchmark"})
    benchmark_rows = [{
        "name": str(row["name"]),
        "kind": str(row.get("kind", "unknown")),
        "samples": int(np.count_nonzero(row["hidden"])),
        "mask_checksum": _mask_hash(row["hidden"]),
        "train_checksum": _mask_hash(row["train"]),
        "depth": float(row.get("depth", 0.0)),
    } for row in locked_folds]
    emit(f"Locked benchmark: {len(locked_folds)} неизменяемых пространственных сценариев")

    per_surface: list[dict[str, list[np.ndarray]]] = [{
        "truth": [], "base": [], "fold": [], "zone": [], "partition": [],
        "ridge": [], "forest": [], "spatial_residual": [],
        "latent_coregionalization": [], "stratigraphic_thickness": [],
    } for _ in values]

    for fold_index, fold in enumerate(locked_folds):
        hidden_ref = np.asarray(fold["hidden"], dtype=bool)
        train_masks = [mask & ~hidden_ref for mask in known]
        trend_bases = [_independent_base(v, train, seed + 1000 * fold_index + 17 * s) for s, (v, train) in enumerate(zip(values, train_masks))]
        canonical_bases = [_canonical_base(v, train, seed + 2000 * fold_index + 31 * s) for s, (v, train) in enumerate(zip(values, train_masks))]
        latent = _fit_latent_coregionalization(
            values, train_masks, trend_bases, features, global_selected, scales,
            seed + 4000 + fold_index, max_rows_per_fold,
        )
        thickness = _fit_thickness_models(
            values, train_masks, trend_bases, features, global_selected, scales,
            seed + 6000 + fold_index, max_rows_per_fold,
        )
        for s in range(len(values)):
            hidden = hidden_ref & known[s]
            if np.count_nonzero(hidden) < 180:
                continue
            idx = np.flatnonzero(hidden.ravel())
            train = train_masks[s]
            selected = selected_rows[s]
            selected_features = [features[i] for i in selected]
            other_bases = [trend_bases[j] for j in range(len(trend_bases)) if j != s]
            models, arrays, spatial = _fit_surface_experts(
                values[s], train, trend_bases[s], selected_features, other_bases,
                scales[s], seed + 8000 + 211 * fold_index + s,
                max_rows_per_fold,
            )
            preds = _predict_surface_experts(models, arrays, spatial, idx)
            latent_pred = _predict_latent(latent, idx)
            thickness_pred = _predict_thickness(thickness, trend_bases, idx)
            distance = distance_transform_edt(~train).astype(np.float32).ravel()[idx]
            q50, q80 = np.percentile(distance, [50.0, 80.0]) if distance.size else (1.0, 2.0)
            zones = np.zeros(idx.size, dtype=np.int8)
            zones[distance > q50] = 1
            zones[distance > q80] = 2
            store = per_surface[s]
            store["truth"].append(values[s].ravel()[idx].astype(np.float32))
            store["base"].append(canonical_bases[s].ravel()[idx].astype(np.float32))
            store["fold"].append(np.full(idx.size, fold_index, dtype=np.int16))
            store["zone"].append(zones)
            from .continuous_routing import sampled_partition
            field=distance_transform_edt(~train)
            store["partition"].append(sampled_partition(field,train,idx))
            base_shift = ((trend_bases[s].ravel()[idx] - canonical_bases[s].ravel()[idx]) / max(scales[s], 1.0e-6)).astype(np.float32)
            for name in ("ridge", "forest", "spatial_residual"):
                store[name].append((base_shift + np.asarray(preds[name], dtype=np.float32)).astype(np.float32))
            if latent_pred is None:
                store["latent_coregionalization"].append(np.zeros(idx.size, dtype=np.float32))
            else:
                store["latent_coregionalization"].append((base_shift + np.asarray(latent_pred[:, s], dtype=np.float32)).astype(np.float32))
            if thickness_pred is None:
                store["stratigraphic_thickness"].append(np.zeros(idx.size, dtype=np.float32))
            else:
                store["stratigraphic_thickness"].append(
                    ((np.asarray(thickness_pred[:, s], dtype=np.float32) - canonical_bases[s].ravel()[idx]) / max(scales[s], 1.0e-6)).astype(np.float32)
                )
        emit(f"Locked benchmark: сценарий {fold_index + 1}/{len(locked_folds)} рассчитан")

    surface_plans: list[dict[str, Any]] = []
    for s, store in enumerate(per_surface):
        if not store["truth"]:
            surface_plans.append({"applied": False, "reason": "Нет контрольных точек"})
            continue
        truth = np.concatenate(store["truth"])
        base = np.concatenate(store["base"])
        fold_ids = np.concatenate(store["fold"])
        zone_ids = np.concatenate(store["zone"])
        experts = {name: np.concatenate(store[name]) for name in (
            "ridge", "forest", "spatial_residual",
            "latent_coregionalization", "stratigraphic_thickness",
        )}
        weights, alpha, _oof, diag = _fit_nested_stack(truth, base, fold_ids, zone_ids, experts, scales[s], zone_partition=np.concatenate(store["partition"]))
        diag.update({
            "surface": surface_names[s],
            "zone_weights": weights,
            "selected_feature_indices": selected_rows[s],
            "selected_features": [feature_names[i] for i in selected_rows[s]],
            "feature_ranking": feature_rankings[s],
            "locked_fold_checksums": [row["mask_checksum"] for row in benchmark_rows],
            "method": "locked_spatial_coregionalization_thickness_residual_kriging",
        })
        surface_plans.append({"alpha": alpha, "weights": weights, **diag})


    full_trend_bases = [_independent_base(v, m, seed + 22000 + s) for s, (v, m) in enumerate(zip(values, known))]
    full_canonical_bases = [_canonical_base(v, m, seed + 24000 + s) for s, (v, m) in enumerate(zip(values, known))]
    latent_full = _fit_latent_coregionalization(
        values, known, full_trend_bases, features, global_selected, scales,
        seed + 26000, max_rows_per_fold * 2,
    )
    thickness_full = _fit_thickness_models(
        values, known, full_trend_bases, features, global_selected, scales,
        seed + 28000, max_rows_per_fold * 2,
    )
    latent_all = _predict_latent(latent_full, np.arange(values[0].size, dtype=np.int64))
    thickness_all = _predict_thickness(thickness_full, full_trend_bases, np.arange(values[0].size, dtype=np.int64))
    outputs: list[np.ndarray] = []
    applied_count = 0
    for s, plan in enumerate(surface_plans):
        raw_values = surface_values[s]
        raw_known = known_masks[s]
        current_native = np.asarray(champion_values[s], dtype=np.float32)
        if not plan.get("applied") or float(plan.get("alpha", 0.0)) <= 0.0:
            outputs.append(current_native.copy())
            continue
        selected = selected_rows[s]
        selected_features = [features[i] for i in selected]
        other_bases = [full_trend_bases[j] for j in range(len(full_trend_bases)) if j != s]
        models, arrays, spatial = _fit_surface_experts(
            values[s], known[s], full_trend_bases[s], selected_features, other_bases,
            scales[s], seed + 30000 + s, max_rows_per_fold * 2,
        )
        n = values[s].size
        pred_store = {name: np.zeros(n, dtype=np.float32) for name in ("ridge", "forest", "spatial_residual")}
        for start in range(0, n, 70000):
            idx = np.arange(start, min(n, start + 70000), dtype=np.int64)
            part = _predict_surface_experts(models, arrays, spatial, idx)
            for name in pred_store:
                pred_store[name][start:start + idx.size] = part[name]
        base_shift_all = ((full_trend_bases[s].ravel() - full_canonical_bases[s].ravel()) / max(scales[s], 1.0e-6)).astype(np.float32)
        for model_name in ("ridge", "forest", "spatial_residual"):
            pred_store[model_name] = (base_shift_all + pred_store[model_name]).astype(np.float32)
        if latent_all is not None:
            pred_store["latent_coregionalization"] = (base_shift_all + np.asarray(latent_all[:, s], dtype=np.float32)).astype(np.float32)
        else:
            pred_store["latent_coregionalization"] = np.zeros(n, dtype=np.float32)
        if thickness_all is not None:
            pred_store["stratigraphic_thickness"] = (
                (np.asarray(thickness_all[:, s], dtype=np.float32) - full_canonical_bases[s].ravel()) / max(scales[s], 1.0e-6)
            ).astype(np.float32)
        else:
            pred_store["stratigraphic_thickness"] = np.zeros(n, dtype=np.float32)

        distance = distance_transform_edt(~known[s]).astype(np.float32)
        unknown_distance = distance[~known[s]]
        q50, q80 = np.percentile(unknown_distance, [50.0, 80.0]) if unknown_distance.size else (1.0, 2.0)
        from .continuous_routing import distance_weights
        zones=distance_weights(distance,q50,q80)
        correction = np.zeros(values[s].shape, dtype=np.float32)
        for zname, zmask in zones.items():
            weights = dict(plan["weights"].get(zname, {}))

            total = sum(max(0.0, float(v)) for k, v in weights.items() if k != "no_change") + max(0.0, float(weights.get("no_change", 0.0)))
            if total <= 1.0e-9:
                continue
            local = np.zeros(values[s].shape, dtype=np.float32)
            for name, weight in weights.items():
                if name == "no_change" or name not in pred_store:
                    continue
                local += np.float32(max(0.0, float(weight)) / total) * pred_store[name].reshape(values[s].shape)
            correction += zmask * np.float32(scales[s] * float(plan["alpha"])) * local


        reliability = np.ones(values[s].shape, dtype=np.float32)
        if selected:
            count = np.zeros(values[s].shape, dtype=np.float32)
            for fi in selected:
                train_sample = features[fi][known[s]]
                lo, hi = np.percentile(train_sample, [0.8, 99.2])
                margin = max(float(hi - lo) * 0.18, 1.0e-6)
                within = np.clip(np.minimum((features[fi] - (lo - margin)) / margin, ((hi + margin) - features[fi]) / margin), 0.0, 1.0)
                count += within.astype(np.float32)
            reliability = count / max(len(selected), 1)
        correction *= (0.25 + 0.75 * reliability)
        residual_reference = np.abs(values[s][known[s]] - full_trend_bases[s][known[s]])
        limit = max(0.03 * scales[s], float(np.percentile(residual_reference, 98.5)) * 0.88)
        correction = np.clip(correction, -limit, limit)
        correction[known[s]] = 0.0
        correction_native = _resize(correction, raw_values.shape, 1).astype(np.float32)
        correction_native = gaussian_filter(correction_native, 0.50).astype(np.float32)
        candidate = current_native + correction_native
        candidate[raw_known] = raw_values[raw_known]
        outputs.append(candidate.astype(np.float32))
        plan["native_correction_p80"] = float(np.percentile(np.abs(correction_native[~raw_known]), 80.0)) if np.any(~raw_known) else 0.0
        plan["native_correction_p95"] = float(np.percentile(np.abs(correction_native[~raw_known]), 95.0)) if np.any(~raw_known) else 0.0
        plan["native_correction_limit"] = float(limit)
        plan["aoa_target_median_reliability"] = float(np.median(_resize(reliability, raw_values.shape, 1)[~raw_known])) if np.any(~raw_known) else 1.0
        applied_count += 1

    return IntegratedFinalResult(outputs, {
        "applied": bool(applied_count),
        "method": "locked_benchmark_champion_coregionalization_thickness_residual_kriging",
        "benchmark": {
            "locked": True,
            "folds": benchmark_rows,
            "reference_known_checksum": _mask_hash(reference_known),
            "same_masks_for_all_experts": True,
        },
        "convex_stacking": {
            "non_negative": True,
            "sum_to_one": True,
            "explicit_no_change_expert": True,
        },
        "global_selected_feature_indices": global_selected,
        "global_selected_features": [feature_names[i] for i in global_selected],
        "stratigraphic_order": _stratigraphic_order(values, known),
        "surfaces": surface_plans,
    })


def self_test(seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ny, nx = 92, 112
    yy, xx = np.indices((ny, nx), dtype=np.float32)
    x = xx / (nx - 1)
    y = yy / (ny - 1)
    latent = 120.0 * np.sin(2.4 * np.pi * x) + 75.0 * np.cos(1.7 * np.pi * y) + 55.0 * np.sin(2.0 * np.pi * (x + y))
    f1 = (np.sin(2.4 * np.pi * x) + 0.15 * rng.normal(size=(ny, nx))).astype(np.float32)
    f2 = (np.cos(1.7 * np.pi * y) + 0.12 * rng.normal(size=(ny, nx))).astype(np.float32)
    f3 = (np.sin(2.0 * np.pi * (x + y)) + 0.10 * rng.normal(size=(ny, nx))).astype(np.float32)
    f4 = gaussian_filter(rng.normal(size=(ny, nx)), 5.0).astype(np.float32)
    surfaces: list[np.ndarray] = []
    for i in range(3):
        thickness = 210.0 + 25.0 * i + 18.0 * np.sin(np.pi * x + 0.3 * i) + 12.0 * np.cos(np.pi * y - 0.2 * i)
        nonlinear = 95.0 * f1 * f2 + 58.0 * np.tanh(1.8 * f3) + 42.0 * (f1 > 0.18).astype(np.float32)
        surface = 800.0 + i * 320.0 + (0.55 + 0.05 * i) * latent + thickness * 0.2 + (0.78 + 0.04 * i) * nonlinear + 8.0 * f4
        surfaces.append(surface.astype(np.float32))
    known = np.ones((ny, nx), dtype=bool)
    known[:, int(nx * 0.70):] = False
    known[int(ny * 0.68):, int(nx * 0.48):] = False
    masks = [known.copy() for _ in surfaces]
    inputs = [arr.copy() for arr in surfaces]
    for arr in inputs:
        arr[~known] = np.nan
    champion: list[np.ndarray] = []
    for s, arr in enumerate(inputs):
        base = _canonical_base(arr, known, 100 + s)

        base[~known] += np.float32(35.0 * np.sin(7.0 * np.pi * x[~known]))
        base[known] = surfaces[s][known]
        champion.append(base.astype(np.float32))
    scales = [max(float(np.percentile(a[known], 95) - np.percentile(a[known], 5)), 1.0) for a in surfaces]
    result = integrated_finalize_surfaces(
        inputs, masks, champion, [f1, f2, f3, f4], ["gravity_x", "gravity_y", "magnetic_tilt", "noise"],
        scales, [f"S{i+1}" for i in range(3)], seed=seed + 900, max_dim=112,
        max_features_per_surface=4, max_rows_per_fold=2600,
    )
    rows = []
    for i, (truth, before, after) in enumerate(zip(surfaces, champion, result.values)):
        mask = ~known
        base_p80 = float(np.percentile(np.abs(truth[mask] - before[mask]), 80.0) / scales[i])
        final_p80 = float(np.percentile(np.abs(truth[mask] - after[mask]), 80.0) / scales[i])
        rows.append({"surface": i, "base_p80": base_p80, "final_p80": final_p80, "improved": final_p80 < base_p80})
        if not np.array_equal(after[known], truth[known]):
            raise AssertionError("Known cells changed")
    if not any(row["improved"] for row in rows):
        raise AssertionError("Integrated finalizer did not improve any surface")
    for surface_diag in result.diagnostics.get("surfaces", []):
        for weights in surface_diag.get("zone_weights", {}).values():
            total = sum(float(v) for v in weights.values())
            if abs(total - 1.0) > 2.0e-4:
                raise AssertionError(f"Convex weights do not sum to one: {total}")
    return {
        "passed": True,
        "rows": rows,
        "benchmark_folds": result.diagnostics.get("benchmark", {}).get("folds", []),
        "applied": result.diagnostics.get("applied"),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), ensure_ascii=False, indent=2))
