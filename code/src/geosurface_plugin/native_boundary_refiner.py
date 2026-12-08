from __future__ import annotations

from .continuous_routing import distance_weights, distance_levels, sector_weights

"""Native-resolution boundary-conditioned refinement.

The older pipeline trained most covariate models on downsampled grids and then
applied them to 100 m rasters.  That changes the physical meaning of every
convolution/gradient and was the main reason that the final pictures barely
changed.  This module keeps the final expert at native resolution and learns
from synthetic boundary gaps that mimic the real missing polygon.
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

from .joint_surface_refiner import (
    _coarse_shape,
    _downsample_surface,
    _make_joint_folds,
    _surface_sector_map,
    _metric,
    _resize,
)
from .full_stack_refiner import _select_surface_features
from .integrated_finalizer import _fit_nested_stack, _independent_base


@dataclass
class NativeBoundaryResult:
    values: list[np.ndarray]
    diagnostics: dict[str, Any]


def _mask_checksum(mask: np.ndarray) -> str:
    packed = np.packbits(np.asarray(mask, dtype=np.uint8).ravel())
    return hashlib.sha256(packed.tobytes()).hexdigest()[:20]


def _robust_stats(array: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    sample = np.asarray(array[mask], dtype=np.float64)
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
    return np.clip((np.asarray(array, dtype=np.float32) - med) / scale, -6.0, 6.0).astype(np.float32)


def _native_independent_base(values: np.ndarray, train: np.ndarray, seed: int, max_dim: int = 720) -> np.ndarray:
    shape = _coarse_shape(values.shape, max_dim)
    work_values, work_train = _downsample_surface(values, train, shape)
    work_base = _independent_base(work_values, work_train, seed)
    base = _resize(work_base, values.shape, 1).astype(np.float32)
    return base


def _native_folds(reference_known: np.ndarray, max_dim: int) -> list[dict[str, Any]]:


    reference_known = np.asarray(reference_known, dtype=bool)
    total = reference_known.size
    known_n = int(np.count_nonzero(reference_known))
    if known_n < max(2500, int(0.08 * total)) or not np.any(~reference_known):
        return []

    inside = distance_transform_edt(reference_known).astype(np.float32)
    outside = distance_transform_edt(~reference_known).astype(np.float32)
    target_dist = outside[~reference_known]
    inside_vals = inside[reference_known]
    target_q = np.percentile(target_dist, [40.0, 68.0, 88.0]) if target_dist.size else np.array([6.0, 12.0, 20.0])
    inside_q = np.percentile(inside_vals, [28.0, 48.0, 68.0]) if inside_vals.size else np.array([6.0, 12.0, 20.0])
    max_inside = max(float(np.max(inside_vals)), 3.0)


    raw_depths = [
        0.42 * float(target_q[0]) + 0.32 * float(inside_q[0]),
        0.55 * float(target_q[1]) + 0.34 * float(inside_q[1]),
        0.68 * float(target_q[2]) + 0.36 * float(inside_q[2]),
    ]
    depths: list[int] = []
    for value, cap in zip(raw_depths, (0.28, 0.45, 0.62)):
        depth = int(round(np.clip(value, 4.0, max(5.0, cap * max_inside))))
        if not depths or depth > depths[-1] + 1:
            depths.append(depth)
    while len(depths) < 3:
        candidate = max(4, int(round((0.24 + 0.16 * len(depths)) * max_inside)))
        if depths and candidate <= depths[-1]:
            candidate = depths[-1] + 3
        depths.append(min(candidate, max(5, int(0.68 * max_inside))))
    depths = sorted(set(depths))[:3]

    min_hidden = max(320, int(0.0016 * total))
    min_train = max(2200, int(0.09 * known_n))
    sectors = _surface_sector_map(reference_known)

    dominant = [
        sector for sector, _count in sorted(
            ((sector, int(np.count_nonzero((~reference_known) & (sectors == sector)))) for sector in range(4)),
            key=lambda item: item[1], reverse=True,
        )
    ]

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(name: str, hidden: np.ndarray, kind: str, split: str, depth: float) -> None:
        hidden = np.asarray(hidden, dtype=bool) & reference_known
        train = reference_known & ~hidden
        hidden_n = int(np.count_nonzero(hidden))
        train_n = int(np.count_nonzero(train))
        if hidden_n < min_hidden or train_n < min_train:
            return
        checksum = _mask_checksum(hidden)
        if checksum in seen:
            return
        seen.add(checksum)
        rows.append({
            "name": name,
            "kind": kind,
            "split": split,
            "depth": float(depth),
            "hidden": hidden,
            "train": train,
            "checksum": checksum,
            "hidden_cells": hidden_n,
            "train_cells": train_n,
        })


    add(f"native_ring_train_{depths[0]}", reference_known & (inside <= depths[0]), "ring", "train", depths[0])
    add(f"native_ring_valid_{depths[1]}", reference_known & (inside <= depths[1]), "ring", "valid", depths[1])
    add(f"native_ring_deep_{depths[2]}", reference_known & (inside <= depths[2]), "deep_ring", "valid", depths[2])

    sector_depth = depths[min(1, len(depths) - 1)]
    for pos, sector in enumerate(dominant):
        split = "train" if pos == 0 else "valid"
        hidden = reference_known & (inside <= sector_depth) & (sectors == sector)
        add(f"native_sector_{sector}_{sector_depth}", hidden, "sector", split, sector_depth)


    coords = np.argwhere(reference_known & (inside >= max(3.0, 0.55 * depths[0])))
    if coords.size:
        h = max(14, reference_known.shape[0] // 9)
        w = max(14, reference_known.shape[1] // 9)
        for position, (frac, split) in enumerate(((0.28, "train"), (0.52, "valid"), (0.76, "valid"))):
            y0, x0 = np.percentile(coords, frac * 100.0, axis=0).astype(int)
            block = np.zeros_like(reference_known)
            block[max(0, y0-h//2):min(reference_known.shape[0], y0+h//2),
                  max(0, x0-w//2):min(reference_known.shape[1], x0+w//2)] = True
            add(f"native_block_{position}", block, "block", split, 0.0)


    def ensure_count(split: str, required: int) -> None:
        nonlocal rows
        current = [row for row in rows if row["split"] == split]
        if len(current) >= required:
            return
        base_hidden = reference_known & (inside <= depths[min(1, len(depths)-1)])
        yy, xx = np.indices(reference_known.shape)
        for axis_name, coordinate in (("x", xx), ("y", yy)):
            values = coordinate[base_hidden]
            if values.size == 0:
                continue
            for quantile in (0.45, 0.55):
                threshold = float(np.quantile(values, quantile))
                side = base_hidden & ((coordinate <= threshold) if quantile <= 0.5 else (coordinate >= threshold))
                add(f"native_fallback_{split}_{axis_name}_{quantile}", side, "fallback_sector", split, sector_depth)
                if len([row for row in rows if row["split"] == split]) >= required:
                    return

    ensure_count("train", 2)
    ensure_count("valid", 2)
    train_rows = [row for row in rows if row["split"] == "train"]
    valid_rows = [row for row in rows if row["split"] == "valid"]
    if len(train_rows) < 2 or len(valid_rows) < 2:
        return []
    return rows


def _static_feature_channels(
    feature_arrays: list[np.ndarray], selected: list[int], known: np.ndarray,
) -> tuple[list[np.ndarray], list[str]]:
    channels: list[np.ndarray] = []
    names: list[str] = []
    for fi in selected:
        raw = np.asarray(feature_arrays[fi], dtype=np.float32)
        z = _standardize(raw, _robust_stats(raw, known))
        low2 = gaussian_filter(z, 2.0, mode="nearest").astype(np.float32)
        low7 = gaussian_filter(z, 7.0, mode="nearest").astype(np.float32)
        low20 = gaussian_filter(z, 20.0, mode="nearest").astype(np.float32)
        gy, gx = np.gradient(low2)
        grad = np.hypot(gx, gy).astype(np.float32)
        grad /= max(float(np.percentile(grad[known], 90.0)), 1.0e-6)
        channels.extend([
            z,
            np.clip(low2 - low7, -4.0, 4.0).astype(np.float32),
            np.clip(low7 - low20, -4.0, 4.0).astype(np.float32),
            np.clip(grad, 0.0, 5.0).astype(np.float32),
        ])
        names.extend([f"f{fi}_raw", f"f{fi}_band_2_7", f"f{fi}_band_7_20", f"f{fi}_grad"])
    return channels, names


def _geometry(train: np.ndarray, base: np.ndarray, scale: float) -> dict[str, np.ndarray | float]:
    distance = gaussian_filter(distance_transform_edt(~train),4.,mode="nearest")
    ndy,ndx=np.gradient(distance)
    magnitude=np.maximum(np.hypot(ndx,ndy),1.)
    yy, xx = np.indices(train.shape, dtype=np.float32)
    norm = np.maximum(distance.astype(np.float32), 1.0)
    q90 = float(np.percentile(distance[~train], 90.0)) if np.any(~train) else 1.0
    base_z = _standardize(base, _robust_stats(base, train))
    smooth2 = gaussian_filter(base_z, 2.0, mode="nearest").astype(np.float32)
    smooth8 = gaussian_filter(base_z, 8.0, mode="nearest").astype(np.float32)
    smooth24 = gaussian_filter(base_z, 24.0, mode="nearest").astype(np.float32)
    gy, gx = np.gradient(smooth2)
    anchor = (gaussian_filter(base,4.,mode="nearest")).astype(np.float32)
    med = float(np.median(base[train])) if np.any(train) else 0.0
    return {
        "distance": np.clip(distance / max(q90, 1.0), 0.0, 3.0).astype(np.float32),
        "dx": (-ndx/magnitude).astype(np.float32),
        "dy": (-ndy/magnitude).astype(np.float32),
        "anchor": np.clip((anchor - med) / max(scale, 1.0e-6), -6.0, 6.0).astype(np.float32),
        "base": base_z,
        "base_gx": np.clip(gx, -4.0, 4.0).astype(np.float32),
        "base_gy": np.clip(gy, -4.0, 4.0).astype(np.float32),
        "base_band_2_8": np.clip(smooth2 - smooth8, -4.0, 4.0).astype(np.float32),
        "base_band_8_24": np.clip(smooth8 - smooth24, -4.0, 4.0).astype(np.float32),
    }


def _design(
    indices: np.ndarray,
    shape: tuple[int, int],
    geom: dict[str, np.ndarray | float],
    static_channels: list[np.ndarray],
    raw_channel_count: int,
) -> np.ndarray:
    yy, xx = np.unravel_index(indices, shape)
    xn = xx.astype(np.float32) / max(shape[1] - 1, 1)
    yn = yy.astype(np.float32) / max(shape[0] - 1, 1)
    columns: list[np.ndarray] = [xn, yn]
    for freq in (1.0, 2.0, 4.0):
        columns.extend([
            np.sin(2.0 * np.pi * freq * xn).astype(np.float32),
            np.cos(2.0 * np.pi * freq * xn).astype(np.float32),
            np.sin(2.0 * np.pi * freq * yn).astype(np.float32),
            np.cos(2.0 * np.pi * freq * yn).astype(np.float32),
        ])
    for key in ("distance", "dx", "dy", "anchor", "base", "base_gx", "base_gy", "base_band_2_8", "base_band_8_24"):
        columns.append(np.asarray(geom[key], dtype=np.float32).ravel()[indices])
    static_samples = [np.asarray(channel, dtype=np.float32).ravel()[indices] for channel in static_channels]
    columns.extend(static_samples)


    centers = (0.18, 0.50, 0.82)
    basis: list[np.ndarray] = []
    for cy in centers:
        for cx in centers:
            b = np.exp(-((xn - cx) ** 2 + (yn - cy) ** 2) / (2.0 * 0.30 ** 2)).astype(np.float32)
            basis.append(b)
    columns.extend(basis)
    raw_positions = list(range(0, min(len(static_samples), raw_channel_count * 4), 4))
    for pos in raw_positions:
        raw = static_samples[pos]
        for b in basis:
            columns.append((raw * b).astype(np.float32))
    return np.column_stack(columns).astype(np.float32)


class _Experts:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self.ridge = Ridge(alpha=4.0)
        self.forest = ExtraTreesRegressor(
            n_estimators=72,
            max_depth=20,
            min_samples_leaf=18,
            max_features=0.68,
            n_jobs=-1,
            random_state=seed + 17,
        )
        self.rff = RBFSampler(gamma=0.075, n_components=224, random_state=seed + 29)
        self.rff_ridge = Ridge(alpha=7.0)

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        self.ridge.fit(x, y)
        self.forest.fit(x, y)
        z = self.rff.fit_transform(x)
        self.rff_ridge.fit(z, y)

    def predict(self, x: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "native_ridge": np.asarray(self.ridge.predict(x), dtype=np.float32),
            "native_forest": np.asarray(self.forest.predict(x), dtype=np.float32),
            "native_rff": np.asarray(self.rff_ridge.predict(self.rff.transform(x)), dtype=np.float32),
        }


def _sample(mask: np.ndarray, maximum: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(mask.ravel())
    if idx.size > maximum:
        idx = rng.choice(idx, maximum, replace=False)
    return np.asarray(idx, dtype=np.int64)


def native_boundary_refine_surfaces(
    surface_values: list[np.ndarray],
    known_masks: list[np.ndarray],
    champion_values: list[np.ndarray],
    feature_arrays: list[np.ndarray],
    feature_names: list[str],
    scales: list[float],
    surface_names: list[str],
    *,
    preferred_feature_rows: list[list[int]] | None = None,
    seed: int = 54121,
    max_dim: int = 900,
    max_features: int = 6,
    rows_per_fold: int = 16000,
    log_callback: Callable[[str], None] | None = None,
) -> NativeBoundaryResult:
    def emit(message: str) -> None:
        if log_callback:
            try:
                log_callback(message)
            except Exception:
                pass

    if not surface_values or not feature_arrays:
        return NativeBoundaryResult(champion_values, {"applied": False, "reason": "Нет поверхностей или трансформант"})
    known_count = np.sum(np.stack(known_masks), axis=0)
    reference = known_count >= max(1, int(math.ceil(0.80 * len(known_masks))))
    folds = _native_folds(reference, max_dim)
    train_folds = [row for row in folds if row["split"] == "train"]
    valid_folds = [row for row in folds if row["split"] == "valid"]
    if not train_folds or not valid_folds:
        return NativeBoundaryResult(champion_values, {"applied": False, "reason": "Не удалось сформировать native boundary folds"})

    outputs: list[np.ndarray] = []
    surface_rows: list[dict[str, Any]] = []
    applied_count = 0
    preferred_feature_rows = preferred_feature_rows or [[] for _ in surface_values]

    for s, (values, known, champion, scale, title) in enumerate(zip(
        surface_values, known_masks, champion_values, scales, surface_names
    )):
        rng = np.random.default_rng(seed + 1009 * s)
        preferred = preferred_feature_rows[s] if s < len(preferred_feature_rows) else []
        selected, ranking = _select_surface_features(
            values, known, feature_arrays, feature_names, preferred,
            min(max_features, len(feature_arrays)), seed + 71 * s,
        )
        selected = selected[:max_features]
        if not selected:
            outputs.append(np.asarray(champion, dtype=np.float32).copy())
            surface_rows.append({"surface": title, "applied": False, "reason": "Не выбраны устойчивые признаки"})
            continue
        emit(f"Native boundary: {title}: {len(selected)} признаков, обучение на исходной сетке")
        static_channels, static_names = _static_feature_channels(feature_arrays, selected, known)

        x_train_parts: list[np.ndarray] = []
        y_train_parts: list[np.ndarray] = []
        fold_cache: list[dict[str, Any]] = []
        for fold_index, fold in enumerate(folds):
            local_train = known & ~fold["hidden"]
            hidden = known & fold["hidden"]
            if np.count_nonzero(hidden) < 500:
                continue
            base = _native_independent_base(values, local_train, seed + 5000 + 211 * fold_index + s)


            champion_context_train = local_train | (~known)
            champion_surrogate = _native_independent_base(
                np.asarray(champion, dtype=np.float32), champion_context_train,
                seed + 6500 + 211 * fold_index + s,
            )
            geom = _geometry(local_train, base, scale)
            idx = _sample(hidden, rows_per_fold, rng)
            x = _design(idx, values.shape, geom, static_channels, len(selected))
            y = ((values.ravel()[idx] - base.ravel()[idx]) / max(scale, 1.0e-6)).astype(np.float32)
            y = np.clip(y, -1.35, 1.35)
            row = {"fold": fold, "base": base, "champion_surrogate": champion_surrogate, "geom": geom, "idx": idx, "x": x, "y": y}
            fold_cache.append(row)
            if fold["split"] == "train":
                x_train_parts.append(x)
                y_train_parts.append(y)

        if not x_train_parts or not fold_cache:
            outputs.append(np.asarray(champion, dtype=np.float32).copy())
            surface_rows.append({"surface": title, "applied": False, "reason": "Недостаточно native boundary samples"})
            continue
        x_train = np.vstack(x_train_parts)
        y_train = np.concatenate(y_train_parts)
        if x_train.shape[0] > 90000:
            take = rng.choice(x_train.shape[0], 90000, replace=False)
            x_train, y_train = x_train[take], y_train[take]
        experts = _Experts(seed + 7000 + s)
        experts.fit(x_train, y_train)

        truth_chunks: list[np.ndarray] = []
        base_chunks: list[np.ndarray] = []
        fold_ids: list[np.ndarray] = []
        zone_ids: list[np.ndarray] = []
        partitions: list[np.ndarray] = []
        pred_chunks: dict[str, list[np.ndarray]] = {name: [] for name in ("native_ridge", "native_forest", "native_rff")}
        valid_number = 0
        for row in fold_cache:
            if row["fold"]["split"] != "valid":
                continue
            raw_preds = experts.predict(row["x"])
            truth_chunks.append(values.ravel()[row["idx"]].astype(np.float32))
            champion_reference = row["champion_surrogate"].ravel()[row["idx"]].astype(np.float32)
            base_chunks.append(champion_reference)
            preds = {
                name: (
                    row["base"].ravel()[row["idx"]].astype(np.float32)
                    + np.float32(scale) * pred
                    - champion_reference
                ) / np.float32(max(scale, 1.0e-6))
                for name, pred in raw_preds.items()
            }
            fold_ids.append(np.full(row["idx"].size, valid_number, dtype=np.int16))
            distance = np.asarray(row["geom"]["distance"], dtype=np.float32).ravel()[row["idx"]]
            q50, q80 = np.percentile(distance, [50.0, 80.0]) if distance.size else (0.5, 1.0)
            zones = np.zeros(distance.size, dtype=np.int8)
            zones[distance > q50] = 1
            zones[distance > q80] = 2
            zone_ids.append(zones)
            from .continuous_routing import sampled_partition
            local_known=known & ~row["fold"]["hidden"]
            partitions.append(sampled_partition(row["geom"]["distance"],local_known,row["idx"]))
            for name, pred in preds.items():
                pred_chunks[name].append(pred)
            valid_number += 1

        if not truth_chunks:
            outputs.append(np.asarray(champion, dtype=np.float32).copy())
            surface_rows.append({"surface": title, "applied": False, "reason": "Нет независимых native validation folds"})
            continue
        truth = np.concatenate(truth_chunks)
        base = np.concatenate(base_chunks)
        fold_id = np.concatenate(fold_ids)
        zone_id = np.concatenate(zone_ids)
        corrections = {name: np.concatenate(parts) for name, parts in pred_chunks.items()}
        weights, alpha, _oof, diag = _fit_nested_stack(truth, base, fold_id, zone_id, corrections, scale, zone_partition=np.concatenate(partitions))
        diag.update({
            "surface": title,
            "method": "native_boundary_multiscale_spatially_varying_ensemble",
            "selected_feature_indices": selected,
            "selected_features": [feature_names[i] for i in selected],
            "feature_ranking": ranking,
            "native_resolution_training": True,
            "training_grid_shape": list(values.shape),
            "fold_checksums": [row["checksum"] for row in folds],
            "zone_weights": weights,
            "static_channels": static_names,
        })
        if not diag.get("applied") or alpha <= 0.0:
            outputs.append(np.asarray(champion, dtype=np.float32).copy())
            surface_rows.append(diag)
            continue


        x_all = np.vstack([row["x"] for row in fold_cache])
        y_all = np.concatenate([row["y"] for row in fold_cache])
        if x_all.shape[0] > 140000:
            take = rng.choice(x_all.shape[0], 140000, replace=False)
            x_all, y_all = x_all[take], y_all[take]
        final_experts = _Experts(seed + 9000 + s)
        final_experts.fit(x_all, y_all)
        base_full = _native_independent_base(values, known, seed + 12000 + s)
        geom_full = _geometry(known, base_full, scale)
        distance = distance_transform_edt(~known).astype(np.float32)
        unknown_distance = distance[~known]
        q50, q80 = np.percentile(unknown_distance, [50.0, 80.0]) if unknown_distance.size else (1.0, 2.0)
        zone_masks = distance_weights(distance,q50,q80)
        weighted_residual = np.zeros(values.shape, dtype=np.float32)
        n = values.size
        chunk = 70000
        for start in range(0, n, chunk):
            idx = np.arange(start, min(n, start + chunk), dtype=np.int64)
            x = _design(idx, values.shape, geom_full, static_channels, len(selected))
            preds = final_experts.predict(x)
            yy, xx = np.unravel_index(idx, values.shape)
            for zname, zmask in zone_masks.items():
                local_select = (zmask[yy, xx]>1e-7) & ~known[yy,xx]
                if not np.any(local_select):
                    continue
                row_weights = dict(weights.get(zname, {}))
                from .continuous_routing import mix_absolute_residuals
                local_preds={name:part[local_select] for name,part in preds.items()}
                local=mix_absolute_residuals(local_preds,base_full[yy[local_select],xx[local_select]],
                    np.asarray(champion)[yy[local_select],xx[local_select]],row_weights,scale)
                weighted_residual[yy[local_select],xx[local_select]] += local*zmask[yy[local_select],xx[local_select]]
        delta_to_champion=weighted_residual



        reliability = np.ones(values.shape, dtype=np.float32)
        for fi in selected:
            train_sample = np.asarray(feature_arrays[fi][known], dtype=np.float32)
            lo, hi = np.percentile(train_sample, [0.5, 99.5])
            margin = max(float(hi - lo) * 0.20, 1.0e-6)
            within = np.clip(
                np.minimum((feature_arrays[fi] - (lo - margin)) / margin, ((hi + margin) - feature_arrays[fi]) / margin),
                0.0, 1.0,
            )
            reliability *= (0.45 + 0.55 * within.astype(np.float32))
        delta_to_champion *= reliability
        validated_delta = np.abs(np.asarray(_oof, dtype=np.float32)) * np.float32(scale)
        residual_limit = float(np.percentile(validated_delta, 98.0)) if validated_delta.size else 0.0
        limit = max(0.035 * scale, min(0.70 * scale, residual_limit if residual_limit > 0.0 else 0.18 * scale))
        delta_to_champion = np.clip(delta_to_champion, -limit, limit)
        feather = np.clip(distance / 10.0, 0.0, 1.0).astype(np.float32)
        candidate = np.asarray(champion, dtype=np.float32) + feather * np.float32(alpha) * delta_to_champion
        candidate[known] = values[known]
        outputs.append(candidate.astype(np.float32))
        diag["native_correction_p80"] = float(np.percentile(np.abs(candidate[~known] - champion[~known]), 80.0))
        diag["native_correction_p95"] = float(np.percentile(np.abs(candidate[~known] - champion[~known]), 95.0))
        diag["native_correction_limit"] = float(limit)
        diag["aoa_target_median_reliability"] = float(np.median(reliability[~known]))
        surface_rows.append(diag)
        applied_count += 1
        emit(f"Native boundary: {title}: accepted={diag.get('applied')} gain={diag.get('validation_gain_percent', 0.0):.2f}%")

    return NativeBoundaryResult(outputs, {
        "applied": bool(applied_count),
        "method": "native_boundary_multiscale_spatially_varying_ensemble",
        "native_resolution": True,
        "physical_scale_consistent": True,
        "folds": [{k: v for k, v in row.items() if k not in {"hidden", "train"}} for row in folds],
        "surfaces": surface_rows,
    })


def self_test(seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ny, nx = 150, 180
    yy, xx = np.indices((ny, nx), dtype=np.float32)
    x = xx / (nx - 1)
    y = yy / (ny - 1)
    f1 = (np.sin(5.0 * np.pi * x) + 0.20 * np.cos(3.0 * np.pi * y)).astype(np.float32)
    f2 = (np.cos(4.0 * np.pi * y + 0.7 * x) + 0.15 * rng.normal(size=(ny, nx))).astype(np.float32)
    f3 = gaussian_filter(rng.normal(size=(ny, nx)), 3.0).astype(np.float32)
    surfaces = [
        (1000 + 260 * x - 170 * y + 120 * f1 + 85 * f2 + 35 * f1 * f2).astype(np.float32),
        (1320 + 230 * x - 155 * y + 105 * f1 + 70 * f2 + 28 * f1 * f2).astype(np.float32),
    ]
    known = np.ones((ny, nx), dtype=bool)
    known[:, int(nx * 0.72):] = False
    known[int(ny * 0.72):, int(nx * 0.52):] = False
    masks = [known.copy() for _ in surfaces]
    inputs = [a.copy() for a in surfaces]
    for a in inputs:
        a[~known] = np.nan
    champions = []
    for i, a in enumerate(inputs):
        base = _native_independent_base(a, known, 100 + i, max_dim=130)
        base[known] = surfaces[i][known]
        champions.append(base)
    scales = [float(np.percentile(a[known], 95) - np.percentile(a[known], 5)) for a in surfaces]
    result = native_boundary_refine_surfaces(
        inputs, masks, champions, [f1, f2, f3], ["gravity_1", "magnetic_1", "noise"], scales,
        ["S1", "S2"], seed=seed + 400, max_dim=130, max_features=3, rows_per_fold=2500,
    )
    rows = []
    for i, (truth, before, after) in enumerate(zip(surfaces, champions, result.values)):
        target = ~known
        b = float(np.percentile(np.abs(truth[target] - before[target]), 80) / scales[i])
        a = float(np.percentile(np.abs(truth[target] - after[target]), 80) / scales[i])
        rows.append({"surface": i, "before": b, "after": a, "improved": a < b})
        if not np.array_equal(after[known], truth[known]):
            raise AssertionError("Known cells changed")
    return {"passed": True, "rows": rows, "diagnostics_applied": result.diagnostics.get("applied")}


if __name__ == "__main__":
    import json
    print(json.dumps(self_test(), ensure_ascii=False, indent=2))
