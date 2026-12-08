from __future__ import annotations

"""Stratigraphic interval-thickness consensus rescue.

This stage is deliberately narrow. It runs only for horizons that still fail the
working-quality gate after the native/sector models. Instead of trying another
absolute-depth regressor, it reconstructs the target from the immediately
adjacent stratigraphic horizons:

    target = upper + thickness(upper -> target)
    target = lower - thickness(target -> lower)

Both thickness fields are trained and validated independently on target-shaped
spatial gaps. Their predictions are combined with the current-run champion by a
non-negative convex stack, separately by direction and distance. Known source
cells are immutable and the main engine's champion guard remains authoritative.
"""

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge

from .full_stack_refiner import _select_surface_features
from .interval_correction_guard import regularize_interval_correction
from .integrated_finalizer import _fit_simplex
from .joint_surface_refiner import _metric, _surface_sector_map
from .native_boundary_refiner import (
    _design,
    _geometry,
    _mask_checksum,
    _native_folds,
    _native_independent_base,
    _robust_stats,
    _sample,
    _standardize,
    _static_feature_channels,
)


@dataclass
class IntervalThicknessResult:
    values: list[np.ndarray]
    diagnostics: dict[str, Any]


HIGH_P80 = 0.12
HIGH_P95 = 0.27
HIGH_R2 = 0.55
HIGH_WORST = 0.18


def _high_gap(metric: dict[str, float], worst: float) -> float:


    return float(
        2.0 * max(0.0, metric["normalized_p80"] - HIGH_P80) / HIGH_P80
        + 1.15 * max(0.0, metric["normalized_p95"] - HIGH_P95) / HIGH_P95
        + 1.15 * max(0.0, HIGH_R2 - metric["r2"]) / HIGH_R2
        + 4.2 * max(0.0, worst - HIGH_WORST) / HIGH_WORST
    )


def _high_gate(metric: dict[str, float], worst: float) -> bool:
    return bool(
        metric["normalized_p80"] <= HIGH_P80
        and metric["normalized_p95"] <= HIGH_P95
        and metric["r2"] >= HIGH_R2
        and worst <= HIGH_WORST
    )


class _ThicknessExperts:
    def __init__(self, seed: int):
        self.ridge = Ridge(alpha=4.5)
        self.forest = ExtraTreesRegressor(
            n_estimators=72,
            max_depth=22,
            min_samples_leaf=10,
            max_features=0.72,
            n_jobs=-1,
            random_state=seed + 11,
        )
        self.rff = RBFSampler(gamma=0.065, n_components=192, random_state=seed + 23)
        self.rff_ridge = Ridge(alpha=7.0)

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        self.ridge.fit(x, y, sample_weight=sample_weight)
        self.forest.fit(x, y, sample_weight=sample_weight)
        z = self.rff.fit_transform(x)
        self.rff_ridge.fit(z, y, sample_weight=sample_weight)

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "ridge": np.asarray(self.ridge.predict(x), dtype=np.float32),
            "forest": np.asarray(self.forest.predict(x), dtype=np.float32),
            "rff": np.asarray(self.rff_ridge.predict(self.rff.transform(x)), dtype=np.float32),
        }


def _safe_positive_stats(values: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, float]:
    sample = np.asarray(values[mask], dtype=np.float64)
    sample = sample[np.isfinite(sample) & (sample > 0.0)]
    if sample.size < 50:
        return 0.0, 1.0, 1.0, 1.0
    q01, q50, q99 = [float(v) for v in np.percentile(sample, [1.0, 50.0, 99.0])]
    robust = max(float(np.percentile(sample, 95.0) - np.percentile(sample, 5.0)), 1.0e-6)
    return q01, q50, q99, robust


def _stratigraphic_order(surface_values: list[np.ndarray], known_masks: list[np.ndarray]) -> list[int]:
    medians: list[tuple[float, int]] = []
    for i, (values, known) in enumerate(zip(surface_values, known_masks)):
        sample = np.asarray(values[known], dtype=np.float64)
        sample = sample[np.isfinite(sample)]
        medians.append((float(np.median(sample)) if sample.size else float(i), i))
    return [i for _m, i in sorted(medians)]


def _neighbour_columns(
    indices: np.ndarray,
    neighbour: np.ndarray,
    thickness_base: np.ndarray,
    train_mask: np.ndarray,
    target_scale: float,
) -> np.ndarray:
    n = np.asarray(neighbour, dtype=np.float32)
    t = np.asarray(thickness_base, dtype=np.float32)
    nz = _standardize(n, _robust_stats(n, train_mask))
    tz = _standardize(t, _robust_stats(t, train_mask))
    ns = gaussian_filter(nz, 3.0, mode="nearest").astype(np.float32)
    ngy, ngx = np.gradient(ns)
    ts2 = gaussian_filter(tz, 2.0, mode="nearest").astype(np.float32)
    ts8 = gaussian_filter(tz, 8.0, mode="nearest").astype(np.float32)
    ts24 = gaussian_filter(tz, 24.0, mode="nearest").astype(np.float32)
    cols = [
        nz, np.clip(ngx, -4.0, 4.0), np.clip(ngy, -4.0, 4.0),
        tz, np.clip(ts2 - ts8, -4.0, 4.0), np.clip(ts8 - ts24, -4.0, 4.0),
        np.clip(t / max(target_scale, 1.0e-6), -6.0, 6.0).astype(np.float32),
    ]
    return np.column_stack([c.ravel()[indices] for c in cols]).astype(np.float32)


def _make_thickness_array(
    target_values: np.ndarray,
    neighbour_values: np.ndarray,
    overlap: np.ndarray,
    *,
    target_is_lower: bool,
) -> np.ndarray:
    if target_is_lower:
        thickness = target_values - neighbour_values
    else:
        thickness = neighbour_values - target_values
    positive = np.asarray(thickness[overlap], dtype=np.float64)
    positive = positive[np.isfinite(positive) & (positive > 0.0)]
    fill = float(np.median(positive)) if positive.size else 1.0
    result = np.full(target_values.shape, fill, dtype=np.float32)
    result[overlap] = np.asarray(thickness[overlap], dtype=np.float32)
    return result


def _fit_side(
    thickness_values: np.ndarray,
    thickness_known: np.ndarray,
    hidden: np.ndarray,
    target_indices: np.ndarray,
    target_shape: tuple[int, int],
    neighbour_surrogate: np.ndarray,
    static_channels: list[np.ndarray],
    raw_feature_count: int,
    target_scale: float,
    seed: int,
    rng: np.random.Generator,
    max_train: int,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]] | None:
    train = thickness_known & ~hidden
    if np.count_nonzero(train) < 2500:
        return None
    base = _native_independent_base(thickness_values, train, seed)
    q01, q50, q99, thick_scale = _safe_positive_stats(thickness_values, train)
    geom = _geometry(train, base, thick_scale)
    train_idx = _sample(train, max_train, rng)
    x_train = _design(train_idx, target_shape, geom, static_channels, raw_feature_count)
    x_train = np.column_stack([
        x_train,
        _neighbour_columns(train_idx, neighbour_surrogate, base, train, target_scale),
    ]).astype(np.float32)
    y_train = ((thickness_values.ravel()[train_idx] - base.ravel()[train_idx]) / max(thick_scale, 1.0e-6)).astype(np.float32)
    y_train = np.clip(y_train, -1.6, 1.6)

    abs_dev = np.abs(thickness_values.ravel()[train_idx] - q50) / max(thick_scale, 1.0e-6)
    weight = (1.0 + 1.8 * np.clip(abs_dev, 0.0, 2.5)).astype(np.float64)
    model = _ThicknessExperts(seed)
    model.fit(x_train, y_train, weight)

    x_target = _design(target_indices, target_shape, geom, static_channels, raw_feature_count)
    x_target = np.column_stack([
        x_target,
        _neighbour_columns(target_indices, neighbour_surrogate, base, train, target_scale),
    ]).astype(np.float32)
    residuals = model.predict(x_target)
    predictions: dict[str, np.ndarray] = {}
    low = max(0.0, q01 * 0.45)
    high = max(q99 * 1.45, q50 * 1.8, low + 1.0e-6)
    for name, residual in residuals.items():
        thick = base.ravel()[target_indices] + np.float32(thick_scale) * residual
        predictions[name] = thick.astype(np.float32)
    return predictions, base, {
        "q01": q01, "median": q50, "q99": q99,
        "scale": thick_scale, "reference_low": low, "reference_high": high,
    }


def _convex_sector_stack(
    truth: np.ndarray,
    base: np.ndarray,
    fold_ids: np.ndarray,
    sector_ids: np.ndarray,
    zone_ids: np.ndarray,
    candidate_values: dict[str, np.ndarray],
    scale: float,
    partition: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, dict[str, float]]], float, np.ndarray, dict[str, Any]]:
    names = list(candidate_values)
    corrections = np.column_stack([
        (candidate_values[name] - base) / max(scale, 1.0e-6) for name in names
    ]).astype(np.float64)
    target = ((truth - base) / max(scale, 1.0e-6)).astype(np.float64)
    unique_folds = np.unique(fold_ids)
    oof_corr = np.zeros_like(target, dtype=np.float64)

    def fit_weights(select: np.ndarray) -> np.ndarray:
        if np.count_nonzero(select) < max(160, 12 * corrections.shape[1]):
            return np.r_[np.zeros(corrections.shape[1]), 1.0]


        base_error = np.abs(target[select])
        q80 = float(np.percentile(base_error, 80.0)) if base_error.size else float("inf")
        local_idx = np.flatnonzero(select)
        hard = local_idx[base_error >= q80]
        fit_idx = np.concatenate([local_idx, hard, hard]) if hard.size else local_idx
        return _fit_simplex(corrections[fit_idx], target[fit_idx])

    for held in unique_folds:
        held_mask = fold_ids == held
        for sector in range(4):
            for zone in range(3):
                test = held_mask if partition is not None else held_mask & (sector_ids == sector) & (zone_ids == zone)
                if not np.any(test):
                    continue
                train = (fold_ids != held) & (sector_ids == sector) & (zone_ids == zone)
                if np.count_nonzero(train) < 220:
                    train = (fold_ids != held) & (sector_ids == sector)
                if np.count_nonzero(train) < 220:
                    train = (fold_ids != held) & (zone_ids == zone)
                if np.count_nonzero(train) < 220:
                    train = fold_ids != held
                weights = fit_weights(train)
                if partition is None:
                    oof_corr[test] = corrections[test] @ weights[:-1]
                else:
                    oof_corr[test] += partition[test,sector,zone]*(corrections[test] @ weights[:-1])

    zone_names = {0: "near", 1: "middle", 2: "far"}
    final_weights: dict[str, dict[str, dict[str, float]]] = {}
    for sector in range(4):
        rows: dict[str, dict[str, float]] = {}
        for zone in range(3):
            select = (sector_ids == sector) & (zone_ids == zone)
            if np.count_nonzero(select) < 220:
                select = sector_ids == sector
            weights = fit_weights(select)
            row = {name: float(v) for name, v in zip(names, weights[:-1]) if v >= 1.0e-4}
            row["no_change"] = float(weights[-1])
            rows[zone_names[zone]] = row
        final_weights[str(sector)] = rows

    base_metric = _metric(truth, base, scale)
    base_fold = [_metric(truth[fold_ids == f], base[fold_ids == f], scale) for f in unique_folds]
    base_worst = max(row["normalized_p80"] for row in base_fold)
    base_gap = _high_gap(base_metric, base_worst)
    safe: dict[str, Any] | None = None
    trials: list[dict[str, float | bool]] = []
    for alpha in (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64, 0.58, 0.52, 0.46, 0.40, 0.34, 0.28, 0.22, 0.18, 0.14, 0.10, 0.075, 0.05, 0.03):
        pred = base + np.float32(alpha * scale) * oof_corr.astype(np.float32)
        metric = _metric(truth, pred, scale)
        fold_rows = [_metric(truth[fold_ids == f], pred[fold_ids == f], scale) for f in unique_folds]
        worst = max(row["normalized_p80"] for row in fold_rows)
        gain = (base_metric["normalized_p80"] - metric["normalized_p80"]) / max(base_metric["normalized_p80"], 1.0e-9)
        worst_gain = (base_worst - worst) / max(base_worst, 1.0e-9)
        gap = _high_gap(metric, worst)
        gap_gain = (base_gap - gap) / max(base_gap, 1.0e-9) if base_gap > 1.0e-12 else 0.0
        reached_high = _high_gate(metric, worst)
        trials.append({
            "alpha": float(alpha), "gain": float(gain), "worst_gain": float(worst_gain),
            "p80": float(metric["normalized_p80"]), "p95": float(metric["normalized_p95"]),
            "worst": float(worst), "r2": float(metric["r2"]),
            "high_confidence_gap": float(gap),
            "high_confidence_gap_gain": float(gap_gain),
            "reached_high_confidence": bool(reached_high),
        })


        p80_safe = metric["normalized_p80"] <= max(HIGH_P80, base_metric["normalized_p80"] * 1.006)
        p95_safe = metric["normalized_p95"] <= max(HIGH_P95, base_metric["normalized_p95"] * 1.010)
        r2_safe = metric["r2"] >= min(HIGH_R2, base_metric["r2"] - 0.006)
        worst_safe = worst <= max(HIGH_WORST, base_worst * 1.002)
        materially_closer = gap_gain >= 0.018 and (worst_gain >= 0.003 or gain >= 0.006 or metric["r2"] > base_metric["r2"] + 0.01)
        accepted = p80_safe and p95_safe and r2_safe and worst_safe and (reached_high or materially_closer)
        if accepted:


            score = (
                gap
                + 0.05 * metric["normalized_p80"]
                + 0.025 * metric["normalized_p95"]
                + 0.07 * worst
                + 0.02 * max(0.0, HIGH_R2 - metric["r2"])
                + (0.0 if reached_high else 0.05)
            )
            row = {
                "alpha": float(alpha), "metric": metric, "worst": float(worst),
                "gain": float(gain), "worst_gain": float(worst_gain),
                "high_gap": float(gap), "gap_gain": float(gap_gain),
                "reached_high": bool(reached_high), "score": float(score),
            }
            if safe is None or row["score"] < safe["score"]:
                safe = row

    common = {
        "base_validation": base_metric,
        "base_worst_fold_normalized_p80": float(base_worst),
        "base_high_confidence_gap": float(base_gap),
        "high_confidence_thresholds": {
            "normalized_p80": HIGH_P80, "normalized_p95": HIGH_P95,
            "r2": HIGH_R2, "worst_fold_normalized_p80": HIGH_WORST,
        },
        "alpha_trials": trials,
    }
    if safe is None:
        return final_weights, 0.0, np.zeros_like(oof_corr, dtype=np.float32), {
            **common,
            "applied": False,
            "refined_validation": base_metric,
            "refined_worst_fold_normalized_p80": float(base_worst),
            "refined_high_confidence_gap": float(base_gap),
            "high_confidence_gap_gain_percent": 0.0,
            "reached_high_confidence": bool(_high_gate(base_metric, base_worst)),
            "validation_gain_percent": 0.0,
            "worst_fold_gain_percent": 0.0,
            "reason": "Dual interval-thickness candidates did not move the locked benchmark safely toward High confidence",
        }
    refined = base + np.float32(safe["alpha"] * scale) * oof_corr.astype(np.float32)
    return final_weights, float(safe["alpha"]), oof_corr.astype(np.float32), {
        **common,
        "applied": True,
        "refined_validation": safe["metric"],
        "refined_worst_fold_normalized_p80": float(safe["worst"]),
        "refined_high_confidence_gap": float(safe["high_gap"]),
        "high_confidence_gap_gain_percent": float(100.0 * safe["gap_gain"]),
        "reached_high_confidence": bool(safe["reached_high"]),
        "validation_gain_percent": float(100.0 * safe["gain"]),
        "worst_fold_gain_percent": float(100.0 * safe["worst_gain"]),
        "safe_alpha": float(safe["alpha"]),
        "locked_prediction_checksum": hashlib.sha256(np.asarray(refined, dtype=np.float32).tobytes()).hexdigest()[:20],
    }


def interval_thickness_refine_surfaces(
    surface_values: list[np.ndarray],
    known_masks: list[np.ndarray],
    champion_values: list[np.ndarray],
    feature_arrays: list[np.ndarray],
    feature_names: list[str],
    scales: list[float],
    surface_names: list[str],
    *,
    preferred_feature_rows: list[list[int]] | None = None,
    target_indices: list[int] | None = None,
    seed: int = 91821,
    max_features: int = 10,
    rows_per_fold: int = 12000,
    log_callback: Callable[[str], None] | None = None,
) -> IntervalThicknessResult:
    def emit(message: str) -> None:
        if log_callback:
            try:
                log_callback(message)
            except Exception:
                pass

    outputs = [np.asarray(v, dtype=np.float32).copy() for v in champion_values]
    if len(surface_values) < 3 or not feature_arrays:
        return IntervalThicknessResult(outputs, {"applied": False, "reason": "Need at least three surfaces and transform grids"})
    preferred_feature_rows = preferred_feature_rows or [[] for _ in surface_values]
    active = set(range(len(surface_values))) if target_indices is None else {int(i) for i in target_indices}
    order = _stratigraphic_order(surface_values, known_masks)
    position = {surface_index: pos for pos, surface_index in enumerate(order)}
    surface_rows: list[dict[str, Any]] = []
    applied_count = 0

    for target_index, (values, known, champion, scale, title) in enumerate(zip(surface_values, known_masks, champion_values, scales, surface_names)):
        if target_index not in active:
            surface_rows.append({"surface": title, "applied": False, "reason": "Surface already meets target quality"})
            continue
        pos = position[target_index]
        upper_index = order[pos - 1] if pos > 0 else None
        lower_index = order[pos + 1] if pos + 1 < len(order) else None
        if upper_index is None and lower_index is None:
            surface_rows.append({"surface": title, "applied": False, "reason": "No adjacent stratigraphic horizon"})
            continue

        preferred = preferred_feature_rows[target_index] if target_index < len(preferred_feature_rows) else []
        selected, ranking = _select_surface_features(
            values, known, feature_arrays, feature_names, preferred,
            min(max_features, len(feature_arrays)), seed + 97 * target_index,
        )
        selected = selected[:max_features]
        if not selected:
            surface_rows.append({"surface": title, "applied": False, "reason": "No stable transform features"})
            continue
        static_channels, static_names = _static_feature_channels(feature_arrays, selected, known)
        folds_all = _native_folds(known, max_dim=max(known.shape))
        ring = [f for f in folds_all if f.get("kind") in {"ring", "deep_ring"}]
        sector = [f for f in folds_all if f.get("kind") in {"sector", "fallback_sector"}]
        block = [f for f in folds_all if f.get("kind") == "block"]
        folds = ring[:3] + sector[:4] + block[:1]
        for row in folds_all:
            if row not in folds:
                folds.append(row)
            if len(folds) >= 8:
                break
        if len(folds) < 4:
            surface_rows.append({"surface": title, "applied": False, "reason": "Not enough target-shaped folds"})
            continue

        rng = np.random.default_rng(seed + 1009 * target_index)
        sector_grid = _surface_sector_map(known)
        pred_parts: dict[str, list[np.ndarray]] = {}
        truth_parts: list[np.ndarray] = []
        base_parts: list[np.ndarray] = []
        fold_parts: list[np.ndarray] = []
        sector_parts: list[np.ndarray] = []
        zone_parts: list[np.ndarray] = []
        partitions: list[np.ndarray] = []
        fold_checksums: list[str] = []
        side_meta: dict[str, Any] = {}

        for fold_index, fold in enumerate(folds):
            hidden = np.asarray(fold["hidden"], dtype=bool) & known
            if np.count_nonzero(hidden) < 500:
                continue
            fold_checksums.append(_mask_checksum(hidden))
            target_context = (known & ~hidden) | (~known)
            target_base = _native_independent_base(np.asarray(champion, dtype=np.float32), target_context, seed + 3000 + 131 * fold_index + target_index)
            idx = _sample(hidden, rows_per_fold, rng)
            candidates: dict[str, np.ndarray] = {}

            for side_name, neighbour_index, target_is_lower in (
                ("upper", upper_index, True),
                ("lower", lower_index, False),
            ):
                if neighbour_index is None:
                    continue
                neighbour_known = known_masks[neighbour_index]
                overlap = known & neighbour_known
                if np.count_nonzero(overlap & ~hidden) < 2500:
                    continue
                neighbour_context = (neighbour_known & ~hidden) | (~neighbour_known)
                neighbour_surrogate = _native_independent_base(
                    np.asarray(champion_values[neighbour_index], dtype=np.float32),
                    neighbour_context,
                    seed + 5000 + 173 * fold_index + 17 * neighbour_index + target_index,
                )
                thickness = _make_thickness_array(
                    values, surface_values[neighbour_index], overlap,
                    target_is_lower=target_is_lower,
                )
                side = _fit_side(
                    thickness, overlap, hidden, idx, values.shape,
                    neighbour_surrogate, static_channels, len(selected), scale,
                    seed + 7000 + 211 * fold_index + 19 * neighbour_index + target_index,
                    rng, max(22000, rows_per_fold * 4),
                )
                if side is None:
                    continue
                predictions, _thick_base, meta = side
                side_meta[side_name] = meta
                neighbour_at_idx = neighbour_surrogate.ravel()[idx]
                for model_name, thick_pred in predictions.items():
                    if target_is_lower:
                        absolute = neighbour_at_idx + thick_pred
                    else:
                        absolute = neighbour_at_idx - thick_pred
                    candidates[f"{side_name}_{model_name}"] = absolute.astype(np.float32)

            if not candidates:
                continue
            if any(name.startswith("upper_") for name in candidates) and any(name.startswith("lower_") for name in candidates):
                for model_name in ("ridge", "forest", "rff"):
                    up = candidates.get(f"upper_{model_name}")
                    low = candidates.get(f"lower_{model_name}")
                    if up is not None and low is not None:
                        candidates[f"dual_{model_name}"] = (0.5 * up + 0.5 * low).astype(np.float32)
            for name, arr in candidates.items():
                pred_parts.setdefault(name, []).append(arr)


            for name in list(pred_parts):
                if len(pred_parts[name]) < len(truth_parts) + 1:
                    pred_parts[name].append(target_base.ravel()[idx].astype(np.float32))
            for name in candidates:
                if len(pred_parts[name]) < len(truth_parts) + 1:
                    pred_parts[name].append(candidates[name])

            truth_parts.append(values.ravel()[idx].astype(np.float32))
            base_parts.append(target_base.ravel()[idx].astype(np.float32))
            fold_parts.append(np.full(idx.size, len(truth_parts) - 1, dtype=np.int16))
            sectors = sector_grid.ravel()[idx].astype(np.int8)
            sector_parts.append(sectors)
            distance = distance_transform_edt(~(known & ~hidden)).astype(np.float32).ravel()[idx]
            q50, q80 = np.percentile(distance, [50.0, 80.0]) if distance.size else (1.0, 2.0)
            zones = np.zeros(idx.size, dtype=np.int8)
            zones[distance > q50] = 1
            zones[distance > q80] = 2
            zone_parts.append(zones)
            from .continuous_routing import sampled_partition
            local_known=known & ~fold["hidden"]
            partitions.append(sampled_partition(distance_transform_edt(~local_known),local_known,idx,sectoral=True))

        if len(truth_parts) < 4 or not pred_parts:
            surface_rows.append({"surface": title, "applied": False, "reason": "Insufficient interval-thickness cross-fit samples"})
            continue

        min_parts = len(truth_parts)
        candidate_values = {
            name: np.concatenate(parts[:min_parts])
            for name, parts in pred_parts.items() if len(parts) >= min_parts
        }
        truth = np.concatenate(truth_parts)
        base = np.concatenate(base_parts)
        fold_ids = np.concatenate(fold_parts)
        sectors = np.concatenate(sector_parts)
        zones = np.concatenate(zone_parts)
        weights, alpha, oof, diag = _convex_sector_stack(
            truth, base, fold_ids, sectors, zones, candidate_values, scale, partition=np.concatenate(partitions),
        )
        diag.update({
            "surface": title,
            "method": "dual_stratigraphic_interval_thickness_consensus",
            "upper_surface_index": upper_index,
            "upper_surface": surface_names[upper_index] if upper_index is not None else None,
            "lower_surface_index": lower_index,
            "lower_surface": surface_names[lower_index] if lower_index is not None else None,
            "selected_feature_indices": selected,
            "selected_features": [feature_names[i] for i in selected],
            "feature_ranking": ranking,
            "fold_checksums": fold_checksums,
            "sector_zone_weights": weights,
            "static_channels": static_names,
            "side_thickness_statistics": side_meta,
            "fold_safe_adjacent_horizons": True,
        })
        if not diag.get("applied") or alpha <= 0.0:
            surface_rows.append(diag)
            continue


        unknown_idx = np.flatnonzero(~known.ravel())
        full_candidates: dict[str, np.ndarray] = {}
        for side_name, neighbour_index, target_is_lower in (
            ("upper", upper_index, True),
            ("lower", lower_index, False),
        ):
            if neighbour_index is None:
                continue
            neighbour_known = known_masks[neighbour_index]
            overlap = known & neighbour_known
            if np.count_nonzero(overlap) < 2500:
                continue
            neighbour_full = np.asarray(champion_values[neighbour_index], dtype=np.float32)
            thickness = _make_thickness_array(values, surface_values[neighbour_index], overlap, target_is_lower=target_is_lower)
            side = _fit_side(
                thickness, overlap, np.zeros_like(known, dtype=bool), unknown_idx,
                values.shape, neighbour_full, static_channels, len(selected), scale,
                seed + 17000 + 41 * neighbour_index + target_index,
                rng, max(50000, rows_per_fold * 6),
            )
            if side is None:
                continue
            predictions, _base, _meta = side
            neighbour_at_unknown = neighbour_full.ravel()[unknown_idx]
            for model_name, thick_pred in predictions.items():
                if target_is_lower:
                    absolute = neighbour_at_unknown + thick_pred
                else:
                    absolute = neighbour_at_unknown - thick_pred
                full_candidates[f"{side_name}_{model_name}"] = absolute.astype(np.float32)
        if any(name.startswith("upper_") for name in full_candidates) and any(name.startswith("lower_") for name in full_candidates):
            for model_name in ("ridge", "forest", "rff"):
                up = full_candidates.get(f"upper_{model_name}")
                low = full_candidates.get(f"lower_{model_name}")
                if up is not None and low is not None:
                    full_candidates[f"dual_{model_name}"] = (0.5 * up + 0.5 * low).astype(np.float32)
        if not full_candidates:
            diag["applied"] = False
            diag["reason"] = "No full-resolution interval candidates"
            surface_rows.append(diag)
            continue

        distance = distance_transform_edt(~known).astype(np.float32)
        unknown_dist = distance[~known]
        q50, q80 = np.percentile(unknown_dist, [50.0, 80.0]) if unknown_dist.size else (1.0, 2.0)
        from .continuous_routing import blend_sector_residuals
        candidate = np.asarray(champion, dtype=np.float32).copy()
        base_unknown = candidate.ravel()[unknown_idx]
        correction = blend_sector_residuals(full_candidates,base_unknown,known,distance,weights,unknown_idx)
        diag['continuous_expert_routing'] = True


        validated = np.abs(oof) * np.float32(scale)
        limit = float(np.percentile(validated, 98.0)) if validated.size else 0.12 * scale
        limit = max(0.02 * scale, min(0.40 * scale, limit))
        correction = np.clip(correction, -limit, limit)
        correction, routing_sigma = regularize_interval_correction(correction, unknown_idx, known)
        diag["correction_routing_smooth_sigma_cells"] = routing_sigma
        feather = np.clip(distance.ravel()[unknown_idx] / 7.0, 0.0, 1.0).astype(np.float32)
        candidate.ravel()[unknown_idx] = base_unknown + np.float32(alpha) * feather * correction


        diag["hard_neighbour_clip_disabled"] = True
        candidate[known] = values[known]
        outputs[target_index] = candidate.astype(np.float32)
        diag["interval_correction_p80"] = float(np.percentile(np.abs(candidate[~known] - champion[~known]), 80.0))
        diag["interval_correction_p95"] = float(np.percentile(np.abs(candidate[~known] - champion[~known]), 95.0))
        diag["interval_correction_limit"] = float(limit)
        surface_rows.append(diag)
        applied_count += 1
        emit(
            f"Interval thickness: {title}: accepted={diag.get('applied')} "
            f"gain={diag.get('validation_gain_percent', 0.0):.2f}% "
            f"worst={diag.get('worst_fold_gain_percent', 0.0):.2f}%"
        )

    return IntervalThicknessResult(outputs, {
        "applied": bool(applied_count),
        "method": "dual_stratigraphic_interval_thickness_consensus",
        "stratigraphic_order": order,
        "stratigraphic_titles": [surface_names[i] for i in order],
        "surfaces": surface_rows,
    })


def self_test(seed: int = 27) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ny, nx = 104, 132
    yy, xx = np.indices((ny, nx), dtype=np.float32)
    xn = xx / (nx - 1)
    yn = yy / (ny - 1)
    f1 = (np.sin(4.4 * np.pi * xn) + 0.4 * np.cos(3.0 * np.pi * yn)).astype(np.float32)
    f2 = (np.cos(3.2 * np.pi * yn + 0.5 * xn) + 0.2 * np.sin(2.5 * np.pi * xn * yn)).astype(np.float32)
    f3 = gaussian_filter(rng.normal(size=(ny, nx)), 2.5).astype(np.float32)
    common = (260.0 * xn + 180.0 * yn + 70.0 * f1 - 45.0 * f2).astype(np.float32)
    thick1 = (155.0 + 24.0 * f1 + 13.0 * f3).astype(np.float32)
    thick2 = (185.0 - 18.0 * f2 + 17.0 * f3).astype(np.float32)
    upper = common
    target = upper + thick1
    lower = target + thick2
    known = ((xn < 0.70) & (yn > 0.08)) | ((xn < 0.55) & (yn > 0.02))
    masks = [known.copy(), known.copy(), known.copy()]
    values = [upper, target, lower]
    champions: list[np.ndarray] = []
    for i, surface in enumerate(values):
        base = _native_independent_base(surface, known, seed + i)
        base[known] = surface[known]
        champions.append(base.astype(np.float32))
    before = _metric(target[~known], champions[1][~known], max(np.ptp(target[known]), 1.0))
    result = interval_thickness_refine_surfaces(
        values, masks, champions, [f1, f2, f3], ["f1", "f2", "f3"],
        [max(np.ptp(v[known]), 1.0) for v in values], ["upper", "target", "lower"],
        target_indices=[1], seed=seed, max_features=3, rows_per_fold=2400,
    )
    after = _metric(target[~known], result.values[1][~known], max(np.ptp(target[known]), 1.0))
    known_ok = bool(np.array_equal(result.values[1][known], target[known]))
    passed = bool(known_ok and after["normalized_p80"] < before["normalized_p80"])
    return {
        "passed": passed,
        "known_cells_preserved": known_ok,
        "before": before,
        "after": after,
        "diagnostics": result.diagnostics,
    }


if __name__ == "__main__":
    import json
    row = self_test()
    print(json.dumps(row, ensure_ascii=False, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value)))
    raise SystemExit(0 if row.get("passed") else 1)
