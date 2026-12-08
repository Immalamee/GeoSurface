from __future__ import annotations

from .continuous_routing import distance_weights, distance_levels, sector_weights

"""Hard-region sector-aware cross-fit refinement.

This stage targets the failure pattern seen in the real project: the same
outer direction remains the worst fold for several surfaces, while the global
model is already good.  It combines three ideas:

* true spatial cross-fitting over every synthetic boundary gap;
* sector/zone-specific convex routing instead of one near/middle/far plan;
* fold-safe cross-surface context (predicted neighbouring horizons, never the
  hidden truth) plus edge-aware diffusion of the accepted correction.

The result is still a candidate.  The current-run champion/export guard in the
main engine decides whether it may replace the current map.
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
class SectorCrossfitResult:
    values: list[np.ndarray]
    diagnostics: dict[str, Any]


HIGH_P80 = 0.12
HIGH_P95 = 0.27
HIGH_R2 = 0.55
HIGH_WORST = 0.18


def _high_gap(metric: dict[str, float], worst: float) -> float:
    return float(
        2.2 * max(0.0, metric["normalized_p80"] - HIGH_P80) / HIGH_P80
        + 1.2 * max(0.0, metric["normalized_p95"] - HIGH_P95) / HIGH_P95
        + 1.0 * max(0.0, HIGH_R2 - metric["r2"]) / HIGH_R2
        + 3.4 * max(0.0, worst - HIGH_WORST) / HIGH_WORST
    )


def _high_gate(metric: dict[str, float], worst: float) -> bool:
    return bool(
        metric["normalized_p80"] <= HIGH_P80
        and metric["normalized_p95"] <= HIGH_P95
        and metric["r2"] >= HIGH_R2
        and worst <= HIGH_WORST
    )


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    if np.count_nonzero(valid) < 1000:
        return 0.0
    av = np.asarray(a[valid], dtype=np.float64)
    bv = np.asarray(b[valid], dtype=np.float64)
    if np.std(av) < 1.0e-8 or np.std(bv) < 1.0e-8:
        return 0.0
    return float(np.corrcoef(av, bv)[0, 1])


def _select_neighbours(
    target: int,
    surface_values: list[np.ndarray],
    known_masks: list[np.ndarray],
    maximum: int = 4,
) -> list[int]:

    medians: list[tuple[float, int]] = []
    for i, (values, known) in enumerate(zip(surface_values, known_masks)):
        finite = values[known & np.isfinite(values)]
        medians.append((float(np.median(finite)) if finite.size else float(i), i))
    order = [i for _median, i in sorted(medians)]
    position = order.index(target)
    chosen: list[int] = []
    for offset in (-1, 1, -2, 2):
        j = position + offset
        if 0 <= j < len(order):
            other = order[j]
            if other != target and other not in chosen:
                chosen.append(other)
        if len(chosen) >= maximum:
            return chosen

    rows: list[tuple[float, int]] = []
    target_values = surface_values[target]
    target_known = known_masks[target]
    target_fill = np.where(
        target_known, target_values, np.nanmedian(target_values[target_known])
    )
    ty, tx = np.gradient(gaussian_filter(target_fill, 3.0, mode="nearest"))
    for other in range(len(surface_values)):
        if other == target or other in chosen:
            continue
        overlap = target_known & known_masks[other]
        if np.count_nonzero(overlap) < 2500:
            continue
        value_corr = abs(_safe_corr(target_values[overlap], surface_values[other][overlap]))
        filled = np.where(
            known_masks[other], surface_values[other],
            np.nanmedian(surface_values[other][known_masks[other]]),
        )
        oy, ox = np.gradient(gaussian_filter(filled, 3.0, mode="nearest"))
        grad_corr = 0.5 * (
            abs(_safe_corr(tx[overlap], ox[overlap]))
            + abs(_safe_corr(ty[overlap], oy[overlap]))
        )
        rows.append((0.68 * value_corr + 0.32 * grad_corr, other))
    rows.sort(reverse=True)
    for _score, other in rows:
        chosen.append(other)
        if len(chosen) >= maximum:
            break
    return chosen


def _cross_columns(
    indices: np.ndarray,
    target_reference: np.ndarray,
    neighbour_references: list[np.ndarray],
    train_mask: np.ndarray,
    target_scale: float,
) -> np.ndarray:
    if not neighbour_references:
        return np.empty((indices.size, 0), dtype=np.float32)
    cols: list[np.ndarray] = []
    target = np.asarray(target_reference, dtype=np.float32)
    for neighbour in neighbour_references:
        other = np.asarray(neighbour, dtype=np.float32)
        stats = _robust_stats(other, train_mask)
        z = _standardize(other, stats)
        diff = np.clip((other - target) / max(target_scale, 1.0e-6), -6.0, 6.0).astype(np.float32)
        smooth_diff = gaussian_filter(diff, 5.0, mode="nearest").astype(np.float32)
        cols.extend([z.ravel()[indices], diff.ravel()[indices], smooth_diff.ravel()[indices]])
    return np.column_stack(cols).astype(np.float32)


def _direction_columns(indices: np.ndarray, shape: tuple[int, int], geom: dict[str, np.ndarray | float]) -> np.ndarray:
    dx = np.asarray(geom["dx"], dtype=np.float32).ravel()[indices]
    dy = np.asarray(geom["dy"], dtype=np.float32).ravel()[indices]
    angle = np.arctan2(dy, dx).astype(np.float32)
    yy, xx = np.unravel_index(indices, shape)
    xn = xx.astype(np.float32) / max(shape[1] - 1, 1)
    yn = yy.astype(np.float32) / max(shape[0] - 1, 1)
    return np.column_stack([
        np.sin(angle), np.cos(angle), np.sin(2.0 * angle), np.cos(2.0 * angle),
        np.sin(3.0 * angle), np.cos(3.0 * angle),
        xn * np.cos(angle), yn * np.sin(angle),
    ]).astype(np.float32)


class _SectorExperts:
    def __init__(self, seed: int):
        self.ridge = Ridge(alpha=5.0)
        self.forest = ExtraTreesRegressor(
            n_estimators=68,
            max_depth=20,
            min_samples_leaf=14,
            max_features=0.68,
            n_jobs=-1,
            random_state=seed + 17,
        )
        self.hard_forest = ExtraTreesRegressor(
            n_estimators=60,
            max_depth=21,
            min_samples_leaf=12,
            max_features=0.72,
            n_jobs=-1,
            random_state=seed + 31,
        )
        self.rff = RBFSampler(gamma=0.055, n_components=192, random_state=seed + 43)
        self.rff_ridge = Ridge(alpha=8.0)

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> None:
        self.ridge.fit(x, y, sample_weight=sample_weight)
        self.forest.fit(x, y, sample_weight=sample_weight)
        hard = np.clip(sample_weight * sample_weight, 1.0, 16.0)
        self.hard_forest.fit(x, y, sample_weight=hard)
        z = self.rff.fit_transform(x)
        self.rff_ridge.fit(z, y, sample_weight=sample_weight)

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "sector_ridge": np.asarray(self.ridge.predict(x), dtype=np.float32),
            "sector_forest": np.asarray(self.forest.predict(x), dtype=np.float32),
            "sector_hard_forest": np.asarray(self.hard_forest.predict(x), dtype=np.float32),
            "sector_rff": np.asarray(self.rff_ridge.predict(self.rff.transform(x)), dtype=np.float32),
        }


def _subsample_stratified(
    x: np.ndarray,
    y: np.ndarray,
    sectors: np.ndarray,
    zones: np.ndarray,
    maximum: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if x.shape[0] <= maximum:
        return x, y, sectors, zones
    take_parts: list[np.ndarray] = []
    combinations = [(s, z) for s in range(4) for z in range(3)]
    quota = max(400, maximum // max(len(combinations), 1))
    for sector, zone in combinations:
        idx = np.flatnonzero((sectors == sector) & (zones == zone))
        if idx.size > quota:
            idx = rng.choice(idx, quota, replace=False)
        take_parts.append(idx)
    selected = np.unique(np.concatenate(take_parts)) if take_parts else np.empty(0, dtype=np.int64)
    if selected.size < maximum:
        remaining = np.setdiff1d(np.arange(x.shape[0]), selected, assume_unique=False)
        need = min(maximum - selected.size, remaining.size)
        if need > 0:
            selected = np.concatenate([selected, rng.choice(remaining, need, replace=False)])
    if selected.size > maximum:
        selected = rng.choice(selected, maximum, replace=False)
    return x[selected], y[selected], sectors[selected], zones[selected]


def _robust_affine_coefficients(
    x: np.ndarray,
    y: np.ndarray,
    *,
    ridge: float = 0.08,
    max_rows: int = 16000,
) -> np.ndarray:


    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    valid = np.all(np.isfinite(x), axis=1) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if y.size < max(120, 18 * x.shape[1]):
        return np.zeros(x.shape[1], dtype=np.float64)
    if y.size > max_rows:


        order = np.argsort(np.abs(y))
        hard = order[-max_rows // 3 :]
        remaining = order[: max(0, order.size - hard.size)]
        step = max(1, remaining.size // max(1, max_rows - hard.size))
        background = remaining[::step][: max_rows - hard.size]
        keep = np.unique(np.concatenate([background, hard]))
        x = x[keep]
        y = y[keep]
    identity = np.eye(x.shape[1], dtype=np.float64)
    identity[0, 0] = 0.0
    beta = np.linalg.solve(x.T @ x + ridge * identity, x.T @ y)
    for _ in range(7):
        residual = y - x @ beta
        mad = max(float(np.median(np.abs(residual - np.median(residual)))) * 1.4826, 1.0e-5)
        cutoff = 1.45 * mad
        weight = np.ones_like(residual)
        outside = np.abs(residual) > cutoff
        weight[outside] = cutoff / np.maximum(np.abs(residual[outside]), 1.0e-12)
        xtw = x.T * weight
        beta = np.linalg.solve(xtw @ x + ridge * identity, xtw @ y)
    return beta.astype(np.float64)


def _crossfit_residual_calibration(
    truth: np.ndarray,
    base: np.ndarray,
    fold_ids: np.ndarray,
    sector_ids: np.ndarray,
    zone_ids: np.ndarray,
    raw_oof: np.ndarray,
    alpha: float,
    scale: float,
    hard_sector: int,
) -> tuple[np.ndarray, dict[str, Any]]:


    truth = np.asarray(truth, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    raw_oof = np.asarray(raw_oof, dtype=np.float64)
    fold_ids = np.asarray(fold_ids)
    sector_ids = np.asarray(sector_ids)
    zone_ids = np.asarray(zone_ids)
    initial_adjustment = float(alpha) * raw_oof
    initial_pred = base + float(scale) * initial_adjustment
    residual = (truth - initial_pred) / max(float(scale), 1.0e-9)
    center = float(np.median(initial_pred))
    level = (initial_pred - center) / max(float(scale), 1.0e-9)

    folds = np.unique(fold_ids)
    oof_calibration = np.zeros_like(residual, dtype=np.float64)
    final_coefficients: dict[str, dict[str, list[float]]] = {}

    def design(select: np.ndarray) -> np.ndarray:
        return np.column_stack([
            np.ones(np.count_nonzero(select), dtype=np.float64),
            level[select],
            initial_adjustment[select],
        ])

    for held in folds:
        held_fold = fold_ids == held
        for sector in range(4):
            for zone in range(3):
                test = held_fold & (sector_ids == sector) & (zone_ids == zone)
                if not np.any(test):
                    continue
                train = (fold_ids != held) & (sector_ids == sector) & (zone_ids == zone)
                if np.count_nonzero(train) < 220:
                    train = (fold_ids != held) & (sector_ids == sector)
                if np.count_nonzero(train) < 220:
                    train = (fold_ids != held) & (zone_ids == zone)
                if np.count_nonzero(train) < 220:
                    train = fold_ids != held
                coefficient = _robust_affine_coefficients(design(train), residual[train])
                oof_calibration[test] = design(test) @ coefficient

    for sector in range(4):
        sector_rows: dict[str, list[float]] = {}
        for zone in range(3):
            select = (sector_ids == sector) & (zone_ids == zone)
            if np.count_nonzero(select) < 220:
                select = sector_ids == sector
            if np.count_nonzero(select) < 220:
                select = np.ones_like(sector_ids, dtype=bool)
            coefficient = _robust_affine_coefficients(design(select), residual[select])
            sector_rows[{0: "near", 1: "middle", 2: "far"}[zone]] = [float(v) for v in coefficient]
        final_coefficients[str(sector)] = sector_rows


    initial_metric = _metric(truth, initial_pred, scale)
    initial_fold_rows = [_metric(truth[fold_ids == f], initial_pred[fold_ids == f], scale) for f in folds]
    initial_worst = max(row["normalized_p80"] for row in initial_fold_rows)
    best: dict[str, Any] | None = None
    trials: list[dict[str, Any]] = []
    for mode in ("hard_sector", "all"):
        active = (sector_ids == int(hard_sector)) if mode == "hard_sector" else np.ones_like(sector_ids, dtype=bool)
        for beta in (1.0, 0.82, 0.68, 0.56, 0.46, 0.36, 0.28, 0.20, 0.14, 0.10, 0.07, 0.05):
            calibration = np.where(active, float(beta) * oof_calibration, 0.0)
            pred = initial_pred + float(scale) * calibration
            metric = _metric(truth, pred, scale)
            fold_rows = [_metric(truth[fold_ids == f], pred[fold_ids == f], scale) for f in folds]
            worst = max(row["normalized_p80"] for row in fold_rows)
            worst_gain = (initial_worst - worst) / max(initial_worst, 1.0e-9)
            p80_gain = (initial_metric["normalized_p80"] - metric["normalized_p80"]) / max(initial_metric["normalized_p80"], 1.0e-9)
            trial = {
                "mode": mode,
                "beta": float(beta),
                "p80": float(metric["normalized_p80"]),
                "p95": float(metric["normalized_p95"]),
                "r2": float(metric["r2"]),
                "worst": float(worst),
                "p80_gain": float(p80_gain),
                "worst_gain": float(worst_gain),
            }
            trials.append(trial)
            tail_ok = metric["normalized_p95"] <= initial_metric["normalized_p95"] * 1.006
            p80_ok = metric["normalized_p80"] <= initial_metric["normalized_p80"] * 1.003
            r2_ok = metric["r2"] >= initial_metric["r2"] - 0.004


            fold_ok = worst_gain >= 0.0025
            if not (tail_ok and p80_ok and r2_ok and fold_ok):
                continue
            score = (
                0.55 * worst
                + 0.26 * metric["normalized_p80"]
                + 0.15 * metric["normalized_p95"]
                + 0.04 * max(0.0, 0.45 - metric["r2"])
            )
            row = {
                "mode": mode,
                "beta": float(beta),
                "metric": metric,
                "worst": float(worst),
                "score": float(score),
                "p80_gain": float(p80_gain),
                "worst_gain": float(worst_gain),
            }
            if best is None or row["score"] < best["score"]:
                best = row

    absolute_oof = np.abs(oof_calibration) * float(scale)
    limit = float(np.percentile(absolute_oof, 97.5)) if absolute_oof.size else 0.0
    limit = max(0.008 * float(scale), min(0.14 * float(scale), limit))
    return oof_calibration.astype(np.float32), {
        "applied": best is not None,
        "mode": best["mode"] if best else "none",
        "beta": float(best["beta"]) if best else 0.0,
        "base_center": float(center),
        "coefficients": final_coefficients,
        "calibration_limit": float(limit),
        "base_validation": initial_metric,
        "base_worst_fold_normalized_p80": float(initial_worst),
        "refined_validation": best["metric"] if best else initial_metric,
        "refined_worst_fold_normalized_p80": float(best["worst"]) if best else float(initial_worst),
        "validation_gain_percent": float(100.0 * best["p80_gain"]) if best else 0.0,
        "worst_fold_gain_percent": float(100.0 * best["worst_gain"]) if best else 0.0,
        "trials": trials,
        "policy": "leave-one-gap-out robust affine residual calibration",
    }


def _sector_zone_stack(
    truth: np.ndarray,
    base: np.ndarray,
    fold_ids: np.ndarray,
    zone_ids: np.ndarray,
    sector_ids: np.ndarray,
    corrections: dict[str, np.ndarray],
    scale: float,
) -> tuple[dict[str, dict[str, dict[str, float]]], float, np.ndarray, dict[str, Any]]:
    names = list(corrections)
    matrix = np.column_stack([corrections[name] for name in names]).astype(np.float64)
    target = ((truth - base) / max(scale, 1.0e-6)).astype(np.float64)
    unique_folds = np.unique(fold_ids)
    oof = np.zeros_like(target, dtype=np.float64)

    def fit_for(train: np.ndarray) -> np.ndarray:
        if np.count_nonzero(train) < max(180, 12 * matrix.shape[1]):
            return np.r_[np.zeros(matrix.shape[1]), 1.0]


        local_target = target[train]
        hard = np.abs(local_target) >= np.percentile(np.abs(local_target), 70.0)
        x = np.vstack([matrix[train], matrix[train][hard]])
        y = np.concatenate([local_target, local_target[hard]])
        return _fit_simplex(x, y)

    for held in unique_folds:
        held_mask = fold_ids == held
        for sector in range(4):
            for zone in range(3):
                test = held_mask & (sector_ids == sector) & (zone_ids == zone)
                if not np.any(test):
                    continue
                train = (fold_ids != held) & (sector_ids == sector) & (zone_ids == zone)
                if np.count_nonzero(train) < max(180, 12 * matrix.shape[1]):
                    train = (fold_ids != held) & (sector_ids == sector)
                if np.count_nonzero(train) < max(180, 12 * matrix.shape[1]):
                    train = (fold_ids != held) & (zone_ids == zone)
                if np.count_nonzero(train) < max(180, 12 * matrix.shape[1]):
                    train = fold_ids != held
                weights = fit_for(train)
                oof[test] = matrix[test] @ weights[:-1]

    zone_names = {0: "near", 1: "middle", 2: "far"}
    final_weights: dict[str, dict[str, dict[str, float]]] = {}
    for sector in range(4):
        sector_row: dict[str, dict[str, float]] = {}
        for zone in range(3):
            select = (sector_ids == sector) & (zone_ids == zone)
            if np.count_nonzero(select) < 180:
                select = sector_ids == sector
            if np.count_nonzero(select) < 180:
                select = np.ones_like(sector_ids, dtype=bool)
            weights = fit_for(select)
            row = {name: float(value) for name, value in zip(names, weights[:-1]) if value >= 1.0e-4}
            row["no_change"] = float(weights[-1])
            sector_row[zone_names[zone]] = row
        final_weights[str(sector)] = sector_row

    base_metric = _metric(truth, base, scale)
    base_fold_metrics = [_metric(truth[fold_ids == f], base[fold_ids == f], scale) for f in unique_folds]
    base_worst = max(row["normalized_p80"] for row in base_fold_metrics)
    base_gap = _high_gap(base_metric, base_worst)
    base_sector = {
        str(s): _metric(truth[sector_ids == s], base[sector_ids == s], scale)
        for s in range(4) if np.count_nonzero(sector_ids == s) >= 100
    }
    hard_sector = max(base_sector, key=lambda key: base_sector[key]["normalized_p80"]) if base_sector else "0"
    safe: dict[str, Any] | None = None
    trials: list[dict[str, float | bool]] = []
    for alpha in (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64, 0.58, 0.52, 0.46, 0.40, 0.34, 0.28, 0.22, 0.16, 0.12, 0.08, 0.05):
        pred = base + np.float32(alpha * scale) * oof.astype(np.float32)
        metric = _metric(truth, pred, scale)
        fold_rows = [_metric(truth[fold_ids == f], pred[fold_ids == f], scale) for f in unique_folds]
        worst = max(row["normalized_p80"] for row in fold_rows)
        hard_mask = sector_ids == int(hard_sector)
        hard_before = base_sector[hard_sector]["normalized_p80"] if hard_sector in base_sector else base_worst
        hard_after = _metric(truth[hard_mask], pred[hard_mask], scale)["normalized_p80"] if np.any(hard_mask) else worst
        gain = (base_metric["normalized_p80"] - metric["normalized_p80"]) / max(base_metric["normalized_p80"], 1.0e-9)
        hard_gain = (hard_before - hard_after) / max(hard_before, 1.0e-9)
        gap = _high_gap(metric, worst)
        gap_gain = (base_gap - gap) / max(base_gap, 1.0e-9) if base_gap > 0.0 else 0.0
        reached_high = _high_gate(metric, worst)

        p80_ok = metric["normalized_p80"] <= base_metric["normalized_p80"] * 1.006
        tail_ok = metric["normalized_p95"] <= base_metric["normalized_p95"] * 1.008
        r2_ok = metric["r2"] >= base_metric["r2"] - 0.008
        worst_ok = worst <= base_worst * 1.003
        strict_progress = gap_gain >= 0.018 and p80_ok and tail_ok and r2_ok and worst_ok
        hard_rescue = (
            hard_gain >= 0.035
            and worst <= base_worst * 0.998
            and metric["normalized_p80"] <= base_metric["normalized_p80"] * 1.010
            and metric["normalized_p95"] <= base_metric["normalized_p95"] * 1.012
            and r2_ok
        )
        high_pass = reached_high and p80_ok and tail_ok and r2_ok
        score = (
            12.0 * gap
            + metric["normalized_p80"]
            + 0.30 * metric["normalized_p95"]
            + 0.75 * worst
            + 0.08 * max(0.0, HIGH_R2 - metric["r2"])
        )
        trials.append({
            "alpha": float(alpha), "gain": float(gain), "hard_sector_gain": float(hard_gain),
            "p80": float(metric["normalized_p80"]), "p95": float(metric["normalized_p95"]),
            "worst": float(worst), "r2": float(metric["r2"]),
            "high_gap": float(gap), "high_gap_gain": float(gap_gain),
            "reached_high_confidence": bool(reached_high),
        })
        if not (high_pass or strict_progress or hard_rescue):
            continue
        row = {
            "alpha": float(alpha), "metric": metric, "worst": float(worst),
            "score": float(score), "hard_after": float(hard_after),
            "hard_gain": float(hard_gain), "gain": float(gain),
            "high_gap": float(gap), "high_gap_gain": float(gap_gain),
            "reached_high_confidence": bool(reached_high),
        }
        if safe is None:
            safe = row
        elif row["reached_high_confidence"] and not safe["reached_high_confidence"]:
            safe = row
        elif row["reached_high_confidence"] == safe["reached_high_confidence"] and row["score"] < safe["score"]:
            safe = row

    if safe is None:
        return final_weights, 0.0, np.zeros_like(oof, dtype=np.float32), {
            "applied": False,
            "validation_gain_percent": 0.0,
            "hard_sector": int(hard_sector),
            "hard_sector_gain_percent": 0.0,
            "base_validation": base_metric,
            "refined_validation": base_metric,
            "base_worst_fold_normalized_p80": float(base_worst),
            "refined_worst_fold_normalized_p80": float(base_worst),
            "base_high_confidence_gap": float(base_gap),
            "refined_high_confidence_gap": float(base_gap),
            "high_confidence_gap_gain_percent": 0.0,
            "reached_high_confidence": bool(_high_gate(base_metric, base_worst)),
            "reason": "Sector cross-fit did not safely reduce the High-confidence gap",
            "alpha_trials": trials,
        }

    refined = base + np.float32(safe["alpha"] * scale) * oof.astype(np.float32)
    calibration_oof, calibration = _crossfit_residual_calibration(
        truth, base, fold_ids, sector_ids, zone_ids, oof,
        float(safe["alpha"]), scale, int(hard_sector),
    )
    selected_metric = safe["metric"]
    selected_worst = float(safe["worst"])
    selected_gain = float(safe["gain"])
    selected_hard_gain = float(safe["hard_gain"])
    selected_gap = float(safe["high_gap"])
    selected_reached = bool(safe["reached_high_confidence"])

    if calibration.get("applied"):
        active = (
            sector_ids == int(hard_sector)
            if calibration.get("mode") == "hard_sector"
            else np.ones_like(sector_ids, dtype=bool)
        )
        calibrated = refined + np.float32(
            float(calibration.get("beta", 0.0)) * scale
        ) * np.where(active, calibration_oof, 0.0).astype(np.float32)
        metric_cal = calibration["refined_validation"]
        worst_cal = float(calibration["refined_worst_fold_normalized_p80"])
        gap_cal = _high_gap(metric_cal, worst_cal)
        safe_cal = (
            gap_cal < selected_gap - 1.0e-6
            and metric_cal["normalized_p80"] <= selected_metric["normalized_p80"] * 1.006
            and metric_cal["normalized_p95"] <= selected_metric["normalized_p95"] * 1.008
            and metric_cal["r2"] >= selected_metric["r2"] - 0.006
        )
        if safe_cal:
            refined = calibrated.astype(np.float32)
            selected_metric = metric_cal
            selected_worst = worst_cal
            selected_gap = gap_cal
            selected_reached = _high_gate(metric_cal, worst_cal)
            selected_gain = (
                base_metric["normalized_p80"] - metric_cal["normalized_p80"]
            ) / max(base_metric["normalized_p80"], 1.0e-9)
            hard_after_cal = _metric(
                truth[sector_ids == int(hard_sector)],
                calibrated[sector_ids == int(hard_sector)],
                scale,
            )["normalized_p80"] if np.any(sector_ids == int(hard_sector)) else selected_worst
            selected_hard_gain = (
                (base_sector[hard_sector]["normalized_p80"] - hard_after_cal)
                / max(base_sector[hard_sector]["normalized_p80"], 1.0e-9)
            ) if hard_sector in base_sector else selected_hard_gain
        else:
            calibration["applied"] = False
            calibration["reason"] = "Calibration did not further reduce the High-confidence gap"

    gap_gain = (base_gap - selected_gap) / max(base_gap, 1.0e-9) if base_gap > 0.0 else 0.0
    return final_weights, float(safe["alpha"]), oof.astype(np.float32), {
        "applied": True,
        "validation_gain_percent": float(100.0 * selected_gain),
        "hard_sector": int(hard_sector),
        "hard_sector_gain_percent": float(100.0 * selected_hard_gain),
        "base_validation": base_metric,
        "refined_validation": selected_metric,
        "base_worst_fold_normalized_p80": float(base_worst),
        "refined_worst_fold_normalized_p80": float(selected_worst),
        "base_high_confidence_gap": float(base_gap),
        "refined_high_confidence_gap": float(selected_gap),
        "high_confidence_gap_gain_percent": float(100.0 * gap_gain),
        "reached_high_confidence": bool(selected_reached),
        "high_confidence_thresholds": {
            "normalized_p80": HIGH_P80,
            "normalized_p95": HIGH_P95,
            "r2": HIGH_R2,
            "worst_fold_normalized_p80": HIGH_WORST,
        },
        "safe_alpha": float(safe["alpha"]),
        "alpha_trials": trials,
        "hard_fold_residual_calibration": calibration,
        "locked_prediction_checksum": hashlib.sha256(np.asarray(refined, dtype=np.float32).tobytes()).hexdigest()[:20],
    }


def _guided_diffusion(
    correction: np.ndarray,
    unknown: np.ndarray,
    guides: list[np.ndarray],
    iterations: int = 12,
) -> np.ndarray:
    if not np.any(unknown) or not guides:
        return np.asarray(correction, dtype=np.float32)
    current = np.asarray(correction, dtype=np.float32).copy()
    normalized: list[np.ndarray] = []
    for guide in guides[:4]:
        g = np.asarray(guide, dtype=np.float32)
        sample = g[np.isfinite(g)]
        if sample.size == 0:
            continue
        med = float(np.median(sample))
        scale = max(float(np.percentile(sample, 90) - np.percentile(sample, 10)), 1.0e-6)
        normalized.append(np.clip((g - med) / scale, -4.0, 4.0).astype(np.float32))
    if not normalized:
        return current
    for _ in range(iterations):
        numerator = 1.8 * current
        denominator = np.full(current.shape, 1.8, dtype=np.float32)
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
            rolled = np.roll(current, shift, axis=axis)
            cost = np.zeros(current.shape, dtype=np.float32)
            for guide in normalized:
                cost += np.abs(guide - np.roll(guide, shift, axis=axis))
            weight = np.exp(-0.85 * cost / max(len(normalized), 1)).astype(np.float32)
            if axis == 0:
                weight[0 if shift == 1 else -1, :] = 0.0
            else:
                weight[:, 0 if shift == 1 else -1] = 0.0
            numerator += weight * rolled
            denominator += weight
        updated = numerator / np.maximum(denominator, 1.0e-6)
        current[unknown] = (0.42 * current[unknown] + 0.58 * updated[unknown]).astype(np.float32)
    return current


def sector_crossfit_refine_surfaces(
    surface_values: list[np.ndarray],
    known_masks: list[np.ndarray],
    champion_values: list[np.ndarray],
    feature_arrays: list[np.ndarray],
    feature_names: list[str],
    scales: list[float],
    surface_names: list[str],
    *,
    preferred_feature_rows: list[list[int]] | None = None,
    seed: int = 74121,
    max_features: int = 12,
    rows_per_fold: int = 12000,
    target_indices: list[int] | None = None,
    log_callback: Callable[[str], None] | None = None,
) -> SectorCrossfitResult:
    def emit(message: str) -> None:
        if log_callback:
            try:
                log_callback(message)
            except Exception:
                pass

    if not surface_values or not feature_arrays:
        return SectorCrossfitResult(champion_values, {"applied": False, "reason": "No surfaces or transforms"})
    reference = np.sum(np.stack(known_masks), axis=0) >= max(1, int(math.ceil(0.80 * len(known_masks))))
    all_folds = _native_folds(reference, max_dim=max(reference.shape))


    ring_rows = [row for row in all_folds if row.get("kind") in {"ring", "deep_ring"}]
    sector_rows = [row for row in all_folds if row.get("kind") == "sector"]
    block_rows = [row for row in all_folds if row.get("kind") in {"block", "fallback_sector"}]
    folds = ring_rows[:3] + sector_rows[:4] + block_rows[:2]

    for row in all_folds:
        if row not in folds:
            folds.append(row)
        if len(folds) >= 9:
            break
    if len(folds) < 4:
        return SectorCrossfitResult(champion_values, {"applied": False, "reason": "Not enough sector cross-fit folds"})
    sector_grid = _surface_sector_map(reference)
    outputs: list[np.ndarray] = []
    surface_rows: list[dict[str, Any]] = []
    preferred_feature_rows = preferred_feature_rows or [[] for _ in surface_values]
    applied = 0

    active_targets = set(range(len(surface_values))) if target_indices is None else {int(i) for i in target_indices}
    for s, (values, known, champion, scale, title) in enumerate(zip(surface_values, known_masks, champion_values, scales, surface_names)):
        if s not in active_targets:
            outputs.append(np.asarray(champion, dtype=np.float32).copy())
            surface_rows.append({"surface": title, "applied": False, "reason": "Surface already meets target quality; sector stage skipped"})
            continue
        rng = np.random.default_rng(seed + 1009 * s)
        preferred = preferred_feature_rows[s] if s < len(preferred_feature_rows) else []
        selected, ranking = _select_surface_features(
            values, known, feature_arrays, feature_names, preferred,
            min(max_features, len(feature_arrays)), seed + 73 * s,
        )
        selected = selected[:max_features]
        neighbours = _select_neighbours(s, surface_values, known_masks, maximum=4)
        if not selected:
            outputs.append(np.asarray(champion, dtype=np.float32).copy())
            surface_rows.append({"surface": title, "applied": False, "reason": "No stable transform features"})
            continue
        emit(f"Sector cross-fit: {title}: features={len(selected)} neighbours={len(neighbours)}")
        static_channels, static_names = _static_feature_channels(feature_arrays, selected, known)
        fold_cache: list[dict[str, Any]] = []
        for fold_index, fold in enumerate(folds):
            hidden = np.asarray(fold["hidden"], dtype=bool) & known
            local_train = known & ~hidden
            if np.count_nonzero(hidden) < 500:
                continue
            target_context = local_train | (~known)
            target_surrogate = _native_independent_base(np.asarray(champion, dtype=np.float32), target_context, seed + 5000 + 211 * fold_index + s)
            neighbour_surrogates: list[np.ndarray] = []
            for neighbour in neighbours:
                neighbour_context = (known_masks[neighbour] & ~fold["hidden"]) | (~known_masks[neighbour])
                neighbour_surrogates.append(_native_independent_base(
                    np.asarray(champion_values[neighbour], dtype=np.float32), neighbour_context,
                    seed + 7000 + 307 * fold_index + 19 * neighbour + s,
                ))
            geom = _geometry(local_train, target_surrogate, scale)
            idx = _sample(hidden, rows_per_fold, rng)
            x = _design(idx, values.shape, geom, static_channels, len(selected))
            x = np.column_stack([
                x,
                _direction_columns(idx, values.shape, geom),
                _cross_columns(idx, target_surrogate, neighbour_surrogates, local_train, scale),
            ]).astype(np.float32)
            y = ((values.ravel()[idx] - target_surrogate.ravel()[idx]) / max(scale, 1.0e-6)).astype(np.float32)
            y = np.clip(y, -1.4, 1.4)
            distance = np.asarray(geom["distance"], dtype=np.float32).ravel()[idx]
            q50, q80 = np.percentile(distance, [50.0, 80.0]) if distance.size else (0.5, 1.0)
            zones = np.zeros(idx.size, dtype=np.int8)
            zones[distance > q50] = 1
            zones[distance > q80] = 2
            sectors = sector_grid.ravel()[idx].astype(np.int8)
            fold_cache.append({
                "fold": fold, "idx": idx, "x": x, "y": y,
                "truth": values.ravel()[idx].astype(np.float32),
                "base": target_surrogate.ravel()[idx].astype(np.float32),
                "zones": zones, "sectors": sectors,
            })
        if len(fold_cache) < 4:
            outputs.append(np.asarray(champion, dtype=np.float32).copy())
            surface_rows.append({"surface": title, "applied": False, "reason": "Not enough fold samples"})
            continue

        pred_parts = {name: [] for name in ("sector_ridge", "sector_forest", "sector_hard_forest", "sector_rff")}
        truth_parts: list[np.ndarray] = []
        base_parts: list[np.ndarray] = []
        fold_parts: list[np.ndarray] = []
        zone_parts: list[np.ndarray] = []
        sector_parts: list[np.ndarray] = []


        for held_index, held in enumerate(fold_cache):
            train_rows = [row for i, row in enumerate(fold_cache) if i != held_index]
            x_train = np.vstack([row["x"] for row in train_rows])
            y_train = np.concatenate([row["y"] for row in train_rows])
            sec_train = np.concatenate([row["sectors"] for row in train_rows])
            zone_train = np.concatenate([row["zones"] for row in train_rows])
            x_train, y_train, sec_train, zone_train = _subsample_stratified(
                x_train, y_train, sec_train, zone_train, 76000, rng,
            )
            sector_p80 = []
            for sector in range(4):
                local = np.abs(y_train[sec_train == sector])
                sector_p80.append(float(np.percentile(local, 80.0)) if local.size else 0.0)
            hard_sector = int(np.argmax(sector_p80))
            sample_weight = np.ones(y_train.size, dtype=np.float64)
            sample_weight += 2.4 * (sec_train == hard_sector)
            sample_weight += 0.55 * (zone_train == 2)
            model = _SectorExperts(seed + 11000 + 997 * held_index + s)
            model.fit(x_train, y_train, sample_weight)
            pred = model.predict(held["x"])
            for name in pred_parts:
                pred_parts[name].append(pred[name])
            truth_parts.append(held["truth"])
            base_parts.append(held["base"])
            fold_parts.append(np.full(held["idx"].size, held_index, dtype=np.int16))
            zone_parts.append(held["zones"])
            sector_parts.append(held["sectors"])

        truth = np.concatenate(truth_parts)
        base = np.concatenate(base_parts)
        fold_ids = np.concatenate(fold_parts)
        zone_ids = np.concatenate(zone_parts)
        sector_ids = np.concatenate(sector_parts)
        corrections = {name: np.concatenate(parts) for name, parts in pred_parts.items()}
        weights, alpha, oof, diag = _sector_zone_stack(
            truth, base, fold_ids, zone_ids, sector_ids, corrections, scale,
        )
        diag.update({
            "surface": title,
            "method": "sector_crossfit_geographical_forest_coregionalization",
            "selected_feature_indices": selected,
            "selected_features": [feature_names[i] for i in selected],
            "feature_ranking": ranking,
            "neighbour_surface_indices": neighbours,
            "neighbour_surfaces": [surface_names[i] for i in neighbours],
            "fold_checksums": [_mask_checksum(row["fold"]["hidden"]) for row in fold_cache],
            "sector_zone_weights": weights,
            "static_channels": static_names,
            "true_leave_one_gap_out_crossfit": True,
        })
        if not diag.get("applied") or alpha <= 0.0:
            outputs.append(np.asarray(champion, dtype=np.float32).copy())
            surface_rows.append(diag)
            continue

        x_all = np.vstack([row["x"] for row in fold_cache])
        y_all = np.concatenate([row["y"] for row in fold_cache])
        sec_all = np.concatenate([row["sectors"] for row in fold_cache])
        zone_all = np.concatenate([row["zones"] for row in fold_cache])
        x_all, y_all, sec_all, zone_all = _subsample_stratified(x_all, y_all, sec_all, zone_all, 105000, rng)
        hard_sector = int(diag.get("hard_sector", 0))
        sample_weight = np.ones(y_all.size, dtype=np.float64)
        sample_weight += 2.8 * (sec_all == hard_sector)
        sample_weight += 0.60 * (zone_all == 2)
        final_model = _SectorExperts(seed + 21000 + s)
        final_model.fit(x_all, y_all, sample_weight)

        geom_full = _geometry(known, np.asarray(champion, dtype=np.float32), scale)
        distance = distance_transform_edt(~known).astype(np.float32)
        unknown_dist = distance[~known]
        q50, q80 = np.percentile(unknown_dist, [50.0, 80.0]) if unknown_dist.size else (1.0, 2.0)
        zone_weight = distance_weights(distance,q50,q80)
        sector_weight = sector_weights(known,convention="quadrant")
        neighbour_full = [np.asarray(champion_values[i], dtype=np.float32) for i in neighbours]
        correction = np.zeros(values.shape, dtype=np.float32)
        n = values.size
        chunk = 60000
        zone_names = {0: "near", 1: "middle", 2: "far"}
        for start in range(0, n, chunk):
            idx = np.arange(start, min(n, start + chunk), dtype=np.int64)
            x = _design(idx, values.shape, geom_full, static_channels, len(selected))
            x = np.column_stack([
                x,
                _direction_columns(idx, values.shape, geom_full),
                _cross_columns(idx, np.asarray(champion, dtype=np.float32), neighbour_full, known, scale),
            ]).astype(np.float32)
            preds = final_model.predict(x)
            yy, xx = np.unravel_index(idx, values.shape)
            for sector in range(4):
                for zone in range(3):
                    zw = zone_weight[zone_names[zone]]
                    select_local = (sector_weight[sector,yy,xx]>1e-7) & (zw[yy,xx]>1e-7) & (~known[yy, xx])
                    if not np.any(select_local):
                        continue
                    row_weights = weights.get(str(sector), {}).get(zone_names[zone], {})
                    active_mass = sum(max(0.0, float(v)) for key, v in row_weights.items() if key != "no_change")
                    if active_mass <= 1.0e-12:
                        continue
                    local = np.zeros(np.count_nonzero(select_local), dtype=np.float32)


                    for name, weight in row_weights.items():
                        if name == "no_change" or name not in preds:
                            continue
                        local += np.float32(max(0.0, float(weight))) * preds[name][select_local]
                    correction[yy[select_local], xx[select_local]] += local*zw[yy[select_local],xx[select_local]]*sector_weight[sector,yy[select_local],xx[select_local]]


        guides = [np.asarray(champion, dtype=np.float32)] + [np.asarray(feature_arrays[i], dtype=np.float32) for i in selected[:3]]
        correction = _guided_diffusion(correction, ~known, guides, iterations=7)


        reliability = np.ones(values.shape, dtype=np.float32)
        for fi in selected:
            train_sample = np.asarray(feature_arrays[fi][known], dtype=np.float32)
            lo, hi = np.percentile(train_sample, [0.5, 99.5])
            margin = max(float(hi - lo) * 0.18, 1.0e-6)
            within = np.clip(
                np.minimum((feature_arrays[fi] - (lo - margin)) / margin, ((hi + margin) - feature_arrays[fi]) / margin),
                0.0, 1.0,
            )
            reliability *= (0.52 + 0.48 * within.astype(np.float32))
        validated_delta = np.abs(oof) * np.float32(scale)
        residual_limit = float(np.percentile(validated_delta, 98.5)) if validated_delta.size else 0.18 * scale
        limit = max(0.03 * scale, min(0.62 * scale, residual_limit))
        correction = np.clip(correction * np.float32(scale), -limit, limit)
        feather = np.clip(distance / 8.0, 0.0, 1.0).astype(np.float32)
        candidate = np.asarray(champion, dtype=np.float32) + np.float32(alpha) * feather * reliability * correction

        calibration = dict(diag.get("hard_fold_residual_calibration", {}))
        if calibration.get("applied"):
            coefficients = calibration.get("coefficients", {})
            mode = str(calibration.get("mode", "none"))
            beta = float(calibration.get("beta", 0.0))
            center = float(calibration.get("base_center", 0.0))
            calibration_limit = float(calibration.get("calibration_limit", 0.10 * scale))
            initial_adjustment_norm = (
                candidate - np.asarray(champion, dtype=np.float32)
            ) / np.float32(max(scale, 1.0e-6))
            level_norm = (candidate - np.float32(center)) / np.float32(max(scale, 1.0e-6))
            calibration_grid = np.zeros(values.shape, dtype=np.float32)
            for sector in range(4):
                if mode == "hard_sector" and sector != hard_sector:
                    continue
                for zone in range(3):
                    row = coefficients.get(str(sector), {}).get(zone_names[zone], [0.,0.,0.])
                    if len(row)!=3:continue
                    local=np.float32(row[0])+np.float32(row[1])*level_norm+np.float32(row[2])*initial_adjustment_norm
                    calibration_grid += (local*sector_weight[sector]*zone_weight[zone_names[zone]]).astype(np.float32)
            calibration_delta = np.clip(
                np.float32(beta * scale) * calibration_grid,
                -np.float32(calibration_limit),
                np.float32(calibration_limit),
            )
            candidate[~known] += (
                feather[~known]
                * reliability[~known]
                * calibration_delta[~known]
            ).astype(np.float32)
            diag["hard_fold_calibration_p80"] = float(
                np.percentile(np.abs(calibration_delta[~known]), 80.0)
            ) if np.any(~known) else 0.0
            diag["hard_fold_calibration_p95"] = float(
                np.percentile(np.abs(calibration_delta[~known]), 95.0)
            ) if np.any(~known) else 0.0

        candidate[known] = values[known]
        outputs.append(candidate.astype(np.float32))
        diag["sector_correction_p80"] = float(np.percentile(np.abs(candidate[~known] - champion[~known]), 80.0))
        diag["sector_correction_p95"] = float(np.percentile(np.abs(candidate[~known] - champion[~known]), 95.0))
        diag["sector_correction_limit"] = float(limit)
        diag["aoa_target_median_reliability"] = float(np.median(reliability[~known]))
        surface_rows.append(diag)
        applied += 1
        emit(f"Sector cross-fit: {title}: accepted={diag.get('applied')} gain={diag.get('validation_gain_percent', 0.0):.2f}% hard={diag.get('hard_sector_gain_percent', 0.0):.2f}%")

    return SectorCrossfitResult(outputs, {
        "applied": bool(applied),
        "method": "sector_crossfit_geographical_forest_coregionalization",
        "fold_count": len(folds),
        "surfaces": surface_rows,
    })


def self_test(seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ny, nx = 96, 126
    yy, xx = np.indices((ny, nx), dtype=np.float32)
    xn = xx / (nx - 1)
    yn = yy / (ny - 1)
    f1 = (np.sin(5.2 * np.pi * xn) + 0.35 * np.cos(3.1 * np.pi * yn)).astype(np.float32)
    f2 = (np.cos(4.0 * np.pi * yn + 0.9 * xn) + 0.18 * np.sin(2.0 * np.pi * xn * yn)).astype(np.float32)
    f3 = gaussian_filter(rng.normal(size=(ny, nx)), 3.0).astype(np.float32)
    sector_shift = np.where((xn > 0.58) & (yn > 0.38), 1.0, 0.0).astype(np.float32)
    truths = [
        (900 + 260*xn - 140*yn + 115*f1 + 55*f2 + 95*sector_shift*f2).astype(np.float32),
        (1220 + 240*xn - 132*yn + 100*f1 + 48*f2 + 82*sector_shift*f2).astype(np.float32),
        (1510 + 220*xn - 124*yn + 92*f1 + 42*f2 + 76*sector_shift*f2).astype(np.float32),
        (1790 + 205*xn - 116*yn + 85*f1 + 38*f2 + 69*sector_shift*f2).astype(np.float32),
    ]
    boundary = 132 + 8*np.sin(yn*6.0) - 18*sector_shift
    known = xx <= boundary
    inputs = [np.where(known, truth, np.nan).astype(np.float32) for truth in truths]
    masks = [known.copy() for _ in truths]
    champions = []
    for i, source in enumerate(inputs):
        base = _native_independent_base(source, known, seed + 100 + i, max_dim=140)
        base[known] = truths[i][known]
        champions.append(base)
    scales = [float(np.percentile(t[known],95)-np.percentile(t[known],5)) for t in truths]
    result = sector_crossfit_refine_surfaces(
        inputs, masks, champions, [f1, f2, f3], ["gravity", "magnetic", "noise"], scales,
        [f"S{i+1}" for i in range(len(truths))], seed=seed+700, max_features=3, rows_per_fold=700,
        target_indices=[0, 1],
    )
    rows = []
    for i, (truth, before, after) in enumerate(zip(truths[:2], champions[:2], result.values[:2])):
        target = ~known
        b = float(np.percentile(np.abs(truth[target]-before[target]),80)/scales[i])
        a = float(np.percentile(np.abs(truth[target]-after[target]),80)/scales[i])
        rows.append({"surface":i,"before":b,"after":a,"improved":a<b})
        if not np.array_equal(after[known], truth[known]):
            raise AssertionError("Known cells changed")
    return {"passed": bool(all(row["improved"] for row in rows)), "rows": rows, "diagnostics_applied": result.diagnostics.get("applied")}


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), ensure_ascii=False, indent=2))
