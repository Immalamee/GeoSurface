from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


@dataclass
class JointRefinementResult:
    values: list[np.ndarray]
    diagnostics: dict[str, Any]


def _coarse_shape(shape: tuple[int, int], max_dim: int) -> tuple[int, int]:
    ny, nx = shape
    factor = min(1.0, float(max_dim) / max(ny, nx))
    return max(64, int(round(ny * factor))), max(64, int(round(nx * factor)))


def _resize(array: np.ndarray, shape: tuple[int, int], order: int = 1) -> np.ndarray:
    array = np.asarray(array)
    if tuple(array.shape) == tuple(shape):
        return array.copy()
    factors = (shape[0] / array.shape[0], shape[1] / array.shape[1])
    return zoom(array, factors, order=order, mode="nearest", prefilter=order > 1)


def _nearest_fill(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if valid.all():
        return values.copy()
    if not valid.any():
        return np.zeros_like(values, dtype=np.float32)
    indices = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    out = values.copy()
    out[~valid] = out[tuple(axis[~valid] for axis in indices)]
    return out


def _downsample_surface(values: np.ndarray, known: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    filled = _nearest_fill(values, known)
    resized = _resize(filled, shape, order=1).astype(np.float32)
    support = _resize(known.astype(np.float32), shape, order=1)
    mask = support >= 0.72
    resized[~mask] = np.nan
    return resized, mask


def _downsample_feature(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    valid = np.isfinite(values)
    return _resize(_nearest_fill(values, valid), shape, order=1).astype(np.float32)


def _robust_scale(values: np.ndarray, mask: np.ndarray) -> float:
    sample = np.asarray(values[mask], dtype=np.float64)
    if sample.size == 0:
        return 1.0
    q05, q95 = np.percentile(sample, [5.0, 95.0])
    scale = float(q95 - q05)
    if not math.isfinite(scale) or scale < 1.0e-8:
        scale = float(np.std(sample))
    return max(scale, 1.0e-6)


def _harmonic_fill(values: np.ndarray, known: np.ndarray, iterations: int = 72) -> np.ndarray:
    out = _nearest_fill(values, known).astype(np.float32)
    unknown = ~known
    if not unknown.any():
        return out
    for _ in range(iterations):
        p = np.pad(out, 1, mode="edge")
        axial = 0.25 * (p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1])
        diagonal = 0.25 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        updated = 0.84 * axial + 0.16 * diagonal
        out[unknown] = updated[unknown]
        out[known] = values[known]
    return out


def _trend_fill(values: np.ndarray, known: np.ndarray, degree: int, seed: int, preserve_known: bool = True) -> np.ndarray:
    ny, nx = values.shape
    yy, xx = np.indices(values.shape, dtype=np.float64)
    xn = xx.ravel() / max(nx - 1, 1)
    yn = yy.ravel() / max(ny - 1, 1)
    cols = [np.ones(values.size), xn, yn]
    if degree >= 2:
        cols.extend([xn * xn, yn * yn, xn * yn])
    if degree >= 3:
        cols.extend([xn**3, yn**3, xn*xn*yn, xn*yn*yn])
    matrix = np.column_stack(cols)
    idx = np.flatnonzero(known.ravel())
    rng = np.random.default_rng(seed)
    if idx.size > 90000:
        idx = rng.choice(idx, 90000, replace=False)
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
    harmonic = _harmonic_fill(train_values, train, iterations=68)
    trend2 = _trend_fill(train_values, train, 2, seed)
    trend3 = _trend_fill(train_values, train, 3, seed + 17)
    distance = distance_transform_edt(~train).astype(np.float32)
    d80 = float(np.percentile(distance[~train], 80)) if (~train).any() else 1.0
    far = np.clip(distance / max(d80, 1.0), 0.0, 1.0)
    out = (0.72 - 0.22 * far) * harmonic + (0.20 + 0.12 * far) * trend2 + (0.08 + 0.10 * far) * trend3
    out[train] = values[train]
    return out.astype(np.float32)


def _surface_sector_map(mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    cy, cx = np.median(coords, axis=0) if coords.size else ((mask.shape[0]-1)/2, (mask.shape[1]-1)/2)
    yy, xx = np.indices(mask.shape, dtype=np.float32)
    angle = (np.arctan2(yy-cy, xx-cx) + 2*np.pi) % (2*np.pi)
    return (np.floor(angle/(0.5*np.pi)).astype(np.int8) % 4)


def _make_joint_folds(reference_known: np.ndarray) -> list[dict[str, Any]]:
    inside = distance_transform_edt(reference_known)
    unknown = ~reference_known
    unknown_dist = distance_transform_edt(unknown)[unknown]
    if unknown_dist.size:
        q45, q75, q92 = [float(v) for v in np.percentile(unknown_dist, [45, 75, 92])]
    else:
        q45, q75, q92 = 4.0, 8.0, 12.0
    max_inside = max(float(np.max(inside)), 3.0)
    depths = sorted(set([
        max(4, min(int(round(q45 * 0.55)), int(max_inside * 0.34))),
        max(7, min(int(round(q75 * 0.72)), int(max_inside * 0.54))),
        max(10, min(int(round(q92 * 0.88)), int(max_inside * 0.74))),
    ]))
    sectors = _surface_sector_map(reference_known)
    sector_sizes = [(s, int(np.count_nonzero(unknown & (sectors == s)))) for s in range(4)]
    dominant = [s for s, _ in sorted(sector_sizes, key=lambda row: row[1], reverse=True)]
    rows: list[dict[str, Any]] = []
    total = reference_known.size
    min_hidden = max(260, int(0.0035 * total))
    min_sector = max(180, int(0.0025 * total))
    min_train = max(1200, int(0.075 * total))
    for i, depth in enumerate(depths):
        hidden = reference_known & (inside <= depth)
        train = reference_known & ~hidden
        if np.count_nonzero(hidden) >= min_hidden and np.count_nonzero(train) >= min_train:
            rows.append({
                "name": f"joint_ring_{depth}", "hidden": hidden, "train": train,
                "kind": "ring", "split": "train" if i < 2 else "valid", "depth": depth,
            })
    if depths:
        depth = depths[min(1, len(depths)-1)]
        for pos, sector in enumerate(dominant[:3]):
            hidden = reference_known & (inside <= depth) & (sectors == sector)
            train = reference_known & ~hidden
            if np.count_nonzero(hidden) >= min_sector and np.count_nonzero(train) >= min_train:
                rows.append({
                    "name": f"joint_sector_{sector}_{depth}", "hidden": hidden, "train": train,
                    "kind": "sector", "split": "train" if pos == 0 else "valid", "depth": depth,
                })
    coords = np.argwhere(reference_known)
    if coords.size:
        for frac, tag in ((0.38, "block_a"), (0.66, "block_b")):
            y0, x0 = np.percentile(coords, frac*100.0, axis=0).astype(int)
            h = max(12, reference_known.shape[0] // 8)
            w = max(12, reference_known.shape[1] // 8)
            block = np.zeros_like(reference_known)
            block[max(0,y0-h//2):min(reference_known.shape[0],y0+h//2), max(0,x0-w//2):min(reference_known.shape[1],x0+w//2)] = True
            hidden = reference_known & block
            train = reference_known & ~hidden
            if np.count_nonzero(hidden) >= min_hidden and np.count_nonzero(train) >= min_train:
                rows.append({"name": f"joint_{tag}", "hidden": hidden, "train": train, "kind": "block", "split": "valid", "depth": 0})
    if rows and not any(r["split"] == "train" for r in rows):
        rows[0]["split"] = "train"
    if rows and not any(r["split"] == "valid" for r in rows):
        rows[-1]["split"] = "valid"
    return rows


def _family(name: str) -> str:
    text = name.lower().replace("ё", "е")
    text = re.sub(r"(?:^|_)(?:гравика|магнитка|gravity|magnetic|трансформанты)(?:_|$)", "_", text)
    text = re.sub(r"_(?:gr|mag)_?\d+$", "", text)
    text = re.sub(r"_\d+$", "", text)
    text = re.sub(r"\d+", "#", text)
    return re.sub(r"_+", "_", text).strip("_") or name.lower()


def _select_features(
    surfaces: list[np.ndarray], known_masks: list[np.ndarray], features: list[np.ndarray], names: list[str],
    max_features: int, preferred_rows: list[list[dict[str, Any]]] | None,
) -> tuple[list[int], list[dict[str, Any]]]:
    common = np.logical_and.reduce(known_masks)
    idx = np.flatnonzero(common.ravel())
    rng = np.random.default_rng(3191)
    if idx.size > 30000:
        idx = rng.choice(idx, 30000, replace=False)
    targets: list[np.ndarray] = []
    for i, (values, known) in enumerate(zip(surfaces, known_masks)):
        trend = _trend_fill(values, known, 2, 900+i, preserve_known=False)
        residual = values.ravel()[idx].astype(np.float64) - trend.ravel()[idx].astype(np.float64)
        residual -= np.mean(residual)
        residual /= max(float(np.std(residual)), 1.0e-9)
        targets.append(residual)
    preferred: dict[int, float] = {}
    for rows in preferred_rows or []:
        for rank, row in enumerate(rows or []):
            try:
                j = int(row["index"])
            except Exception:
                continue
            score = float(row.get("score", 0.0))
            preferred[j] = max(preferred.get(j, 0.0), score + 0.12 / (1.0 + rank))
    scored: list[dict[str, Any]] = []
    for j, arr in enumerate(features):
        col = arr.ravel()[idx].astype(np.float64)
        finite = np.isfinite(col)
        if np.count_nonzero(finite) < max(1000, int(0.94*idx.size)):
            continue
        med = float(np.nanmedian(col)); col = np.where(finite, col, med)
        col -= np.mean(col)
        std = float(np.std(col))
        if std < 1.0e-9:
            continue
        col /= std
        corrs = [float(np.mean(col*t)) for t in targets]
        abs_corr = np.abs(corrs)
        score = 0.55*float(np.max(abs_corr)) + 0.30*float(np.median(abs_corr)) + 0.15*float(np.mean(abs_corr))
        score += 0.18*preferred.get(j, 0.0)
        scored.append({
            "index": j, "name": names[j], "family": _family(names[j]), "score": float(score),
            "max_abs_corr": float(np.max(abs_corr)), "median_abs_corr": float(np.median(abs_corr)),
            "preferred_score": float(preferred.get(j, 0.0)),
        })
    scored.sort(key=lambda row: row["score"], reverse=True)
    selected: list[int] = []
    family_count: dict[str, int] = {}
    source_count = {"gravity": 0, "magnetic": 0}
    for row in scored:
        if row["score"] < 0.035:
            continue
        fam = row["family"]
        if family_count.get(fam, 0) >= 2:
            continue
        low = row["name"].lower()
        source = "magnetic" if ("магнит" in low or "mag_" in low) else "gravity"
        if source_count[source] >= max(6, int(math.ceil(max_features*0.72))):
            continue
        selected.append(int(row["index"]))
        family_count[fam] = family_count.get(fam, 0) + 1
        source_count[source] += 1
        if len(selected) >= max_features:
            break
    if len(selected) < min(8, max_features):
        for row in scored:
            j = int(row["index"])
            if j not in selected:
                selected.append(j)
            if len(selected) >= min(max_features, 12):
                break
    selected_set = set(selected)
    return selected, [row for row in scored if row["index"] in selected_set]


def _feature_stats(arrays: list[np.ndarray]) -> list[tuple[float, float]]:
    stats: list[tuple[float, float]] = []
    for arr in arrays:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            stats.append((0.0, 1.0))
        else:
            med = float(np.median(finite))
            scale = max(float(np.percentile(finite, 95) - np.percentile(finite, 5)), 1.0e-6)
            stats.append((med, scale))
    return stats


def _spatial_geometry(train_reference: np.ndarray) -> dict[str, np.ndarray | float]:
    distance, indices = distance_transform_edt(
        ~train_reference, return_distances=True, return_indices=True
    )
    distance = distance.astype(np.float32)
    nearest_y = indices[0].astype(np.int32, copy=False)
    nearest_x = indices[1].astype(np.int32, copy=False)
    yy, xx = np.indices(train_reference.shape, dtype=np.float32)
    unknown = ~train_reference
    q92 = float(np.percentile(distance[unknown], 92)) if unknown.any() else 1.0
    q92 = max(q92, 1.0)
    dx = (nearest_x.astype(np.float32) - xx) / q92
    dy = (nearest_y.astype(np.float32) - yy) / q92
    angle = np.arctan2(dy, dx)
    return {
        "distance": distance,
        "q92": q92,
        "nearest_y": nearest_y,
        "nearest_x": nearest_x,
        "dx": np.clip(dx, -3.0, 3.0).astype(np.float32),
        "dy": np.clip(dy, -3.0, 3.0).astype(np.float32),
        "angle_sin": np.sin(angle).astype(np.float32),
        "angle_cos": np.cos(angle).astype(np.float32),
    }


def _spatial_basis_arrays(xn: np.ndarray, yn: np.ndarray) -> list[np.ndarray]:

    channels: list[np.ndarray] = []
    for count, sigma in ((3, 0.42), (5, 0.23)):
        centers = np.linspace(0.0, 1.0, count, dtype=np.float32)
        inv = np.float32(0.5 / (sigma * sigma))
        for cy in centers:
            for cx in centers:
                r2 = (xn - cx) ** 2 + (yn - cy) ** 2
                channels.append(np.exp(-r2 * inv).astype(np.float32))
    return channels


def _base_channels(
    bases: list[np.ndarray], medians: list[float], scales: list[float],
    nearest_y: np.ndarray, nearest_x: np.ndarray,
) -> list[np.ndarray]:
    channels: list[np.ndarray] = []
    for base, med, scale in zip(bases, medians, scales):
        safe_scale = max(scale, 1.0e-6)
        z = ((base-med)/safe_scale).astype(np.float32)
        lap = gaussian_filter(z, 1.2) - gaussian_filter(z, 3.4)
        anchor = ((base[nearest_y, nearest_x] - med) / safe_scale).astype(np.float32)
        delta = (z - anchor).astype(np.float32)
        channels.extend([
            np.clip(z, -4, 4), np.clip(lap, -2, 2),
            np.clip(anchor, -4, 4), np.clip(delta, -3, 3),
        ])
    return channels


def _input_channels(
    bases: list[np.ndarray], train_reference: np.ndarray, selected_features: list[np.ndarray],
    stats: list[tuple[float,float]], medians: list[float], scales: list[float],
) -> list[np.ndarray]:
    ny, nx = bases[0].shape
    yy, xx = np.indices((ny,nx), dtype=np.float32)
    xn = xx/max(nx-1,1); yn = yy/max(ny-1,1)
    geom = _spatial_geometry(train_reference)
    dn = np.clip(geom["distance"]/float(geom["q92"]),0,2.5).astype(np.float32)
    channels: list[np.ndarray] = [
        xn, yn, np.sin(2*np.pi*xn), np.cos(2*np.pi*xn),
        np.sin(2*np.pi*yn), np.cos(2*np.pi*yn), dn, dn*dn,
        geom["dx"], geom["dy"], geom["angle_sin"], geom["angle_cos"],
        train_reference.astype(np.float32),
    ]
    channels.extend(_spatial_basis_arrays(xn, yn))
    for arr,(med,scale) in zip(selected_features,stats):
        z = np.clip((arr-med)/scale,-4,4).astype(np.float32)
        channels.extend([z, np.tanh(z).astype(np.float32)])
    channels.extend(_base_channels(
        bases, medians, scales,
        geom["nearest_y"], geom["nearest_x"],
    ))
    return channels


def _native_context(
    bases: list[np.ndarray], train_reference: np.ndarray, medians: list[float], scales: list[float],
) -> dict[str, Any]:
    geometry = _spatial_geometry(train_reference)
    laplacians: list[np.ndarray] = []
    for base, med, scale in zip(bases, medians, scales):
        z = ((base - med) / max(scale, 1.0e-6)).astype(np.float32)
        laplacians.append((gaussian_filter(z, 1.2) - gaussian_filter(z, 3.4)).astype(np.float32))
    geometry["laplacians"] = laplacians
    return geometry


def _native_matrix_chunk(
    indices: np.ndarray, shape: tuple[int, int], bases: list[np.ndarray], train_reference: np.ndarray,
    selected_features: list[np.ndarray], stats: list[tuple[float, float]], medians: list[float], scales: list[float],
    context: dict[str, Any],
) -> np.ndarray:
    ny, nx = shape
    yy, xx = np.unravel_index(indices, shape)
    xn = xx.astype(np.float32) / max(nx - 1, 1)
    yn = yy.astype(np.float32) / max(ny - 1, 1)
    dist = context["distance"].ravel()[indices]
    dn = np.clip(dist / max(float(context["q92"]), 1.0), 0.0, 2.5).astype(np.float32)
    cols: list[np.ndarray] = [
        xn, yn, np.sin(2*np.pi*xn).astype(np.float32), np.cos(2*np.pi*xn).astype(np.float32),
        np.sin(2*np.pi*yn).astype(np.float32), np.cos(2*np.pi*yn).astype(np.float32),
        dn, dn*dn,
        context["dx"].ravel()[indices], context["dy"].ravel()[indices],
        context["angle_sin"].ravel()[indices], context["angle_cos"].ravel()[indices],
        train_reference.ravel()[indices].astype(np.float32),
    ]
    cols.extend(_spatial_basis_arrays(xn, yn))
    for arr, (med, scale) in zip(selected_features, stats):
        z = np.clip((arr.ravel()[indices] - med) / scale, -4, 4).astype(np.float32)
        cols.extend([z, np.tanh(z).astype(np.float32)])
    nearest_y = context["nearest_y"].ravel()[indices]
    nearest_x = context["nearest_x"].ravel()[indices]
    for base, med, scale, lap in zip(bases, medians, scales, context["laplacians"]):
        safe_scale = max(scale, 1.0e-6)
        z = np.clip((base.ravel()[indices] - med) / safe_scale, -4, 4).astype(np.float32)
        anchor = np.clip((base[nearest_y, nearest_x] - med) / safe_scale, -4, 4).astype(np.float32)
        delta = np.clip(z - anchor, -3, 3).astype(np.float32)
        cols.extend([z, np.clip(lap.ravel()[indices], -2, 2).astype(np.float32), anchor, delta])
    return np.column_stack(cols).astype(np.float32)


def _native_tile_channels(
    y0: int, y1: int, x0: int, x1: int, shape: tuple[int, int], bases: list[np.ndarray],
    train_reference: np.ndarray, selected_features: list[np.ndarray], stats: list[tuple[float, float]],
    medians: list[float], scales: list[float], context: dict[str, Any],
) -> list[np.ndarray]:
    ny, nx = shape
    yy, xx = np.indices((y1-y0, x1-x0), dtype=np.float32)
    xn = (xx + x0) / max(nx - 1, 1); yn = (yy + y0) / max(ny - 1, 1)
    dn = np.clip(context["distance"][y0:y1, x0:x1] / max(float(context["q92"]), 1.0), 0.0, 2.5).astype(np.float32)
    channels: list[np.ndarray] = [
        xn.astype(np.float32), yn.astype(np.float32), np.sin(2*np.pi*xn).astype(np.float32), np.cos(2*np.pi*xn).astype(np.float32),
        np.sin(2*np.pi*yn).astype(np.float32), np.cos(2*np.pi*yn).astype(np.float32), dn, dn*dn,
        context["dx"][y0:y1, x0:x1], context["dy"][y0:y1, x0:x1],
        context["angle_sin"][y0:y1, x0:x1], context["angle_cos"][y0:y1, x0:x1],
        train_reference[y0:y1, x0:x1].astype(np.float32),
    ]
    channels.extend(_spatial_basis_arrays(xn, yn))
    for arr, (med, scale) in zip(selected_features, stats):
        z = np.clip((arr[y0:y1, x0:x1] - med) / scale, -4, 4).astype(np.float32)
        channels.extend([z, np.tanh(z).astype(np.float32)])
    nearest_y = context["nearest_y"][y0:y1, x0:x1]
    nearest_x = context["nearest_x"][y0:y1, x0:x1]
    for base, med, scale, lap in zip(bases, medians, scales, context["laplacians"]):
        safe_scale = max(scale, 1.0e-6)
        z = np.clip((base[y0:y1, x0:x1] - med) / safe_scale, -4, 4).astype(np.float32)
        anchor = np.clip((base[nearest_y, nearest_x] - med) / safe_scale, -4, 4).astype(np.float32)
        delta = np.clip(z - anchor, -3, 3).astype(np.float32)
        channels.extend([z, np.clip(lap[y0:y1, x0:x1], -2, 2).astype(np.float32), anchor, delta])
    return channels


def _matrix_from_channels(channels: list[np.ndarray], indices: np.ndarray) -> np.ndarray:
    return np.column_stack([channel.ravel()[indices] for channel in channels]).astype(np.float32)


def _metric(truth: np.ndarray, pred: np.ndarray, scale: float) -> dict[str,float]:
    valid = np.isfinite(truth) & np.isfinite(pred)
    if np.count_nonzero(valid) == 0:
        return {"n":0,"mae":float("inf"),"p80":float("inf"),"p95":float("inf"),"bias":float("inf"),"r2":-float("inf"),"normalized_p80":float("inf"),"normalized_p95":float("inf")}
    t=truth[valid].astype(np.float64); p=pred[valid].astype(np.float64)
    e=p-t; ae=np.abs(e)
    ss_res=float(np.sum(e*e)); ss_tot=float(np.sum((t-np.mean(t))**2))
    mae=float(np.mean(ae)); p80=float(np.percentile(ae,80)); p95=float(np.percentile(ae,95)); rmse=float(np.sqrt(np.mean(e*e)))
    bias=float(np.mean(e)); r2=float(1.0-ss_res/ss_tot) if ss_tot>1e-9 else 0.0
    nmae=mae/scale; np80=p80/scale; np95=p95/scale
    score=np80+0.28*np95+0.12*abs(bias)/scale+0.08*max(0.0,0.45-r2)
    return {
        "n":int(ae.size), "mae":mae, "p80":p80, "p95":p95, "rmse":rmse,
        "bias":bias, "r2":r2, "normalized_mae":nmae, "normalized_p80":np80, "normalized_p95":np95, "score":float(score),
    }


class _LatentBoost:
    def __init__(self, seed: int):
        self.seed=seed; self.center=None; self.components=None; self.models=[]
    def fit(self,x:np.ndarray,y:np.ndarray)->None:
        self.center=np.mean(y,axis=0)
        centered=y-self.center
        _u,s,vt=np.linalg.svd(centered,full_matrices=False)
        explained=np.cumsum(s*s)/max(float(np.sum(s*s)),1e-12)
        rank=int(np.searchsorted(explained,0.995)+1)
        rank=max(1,min(rank,4,y.shape[1]))
        self.components=vt[:rank]
        scores=centered@self.components.T
        self.models=[]
        for i in range(rank):
            model=HistGradientBoostingRegressor(
                loss="squared_error", learning_rate=0.07, max_iter=48, max_leaf_nodes=15,
                min_samples_leaf=70, l2_regularization=0.45, max_bins=96, early_stopping=True,
                validation_fraction=0.10, n_iter_no_change=6, random_state=self.seed+i,
            )
            model.fit(x,scores[:,i]); self.models.append(model)
    def predict(self,x:np.ndarray)->np.ndarray:
        scores=np.column_stack([m.predict(x) for m in self.models])
        return (scores@self.components+self.center).astype(np.float32)


class _JointCNN:
    def __init__(self,input_channels:int,outputs:int,seed:int,use_gpu:bool):
        import torch
        torch.manual_seed(seed)
        self.torch=torch
        self.device=torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")

        class GatedConv(torch.nn.Module):
            def __init__(self, cin:int, cout:int, dilation:int=1):
                super().__init__()
                self.feature=torch.nn.Conv2d(cin,cout,3,padding=dilation,dilation=dilation)
                self.gate=torch.nn.Conv2d(cin,cout,3,padding=dilation,dilation=dilation)
                groups=8 if cout % 8 == 0 else 4
                self.norm=torch.nn.GroupNorm(groups,cout)
            def forward(self,x):
                feat=self.norm(self.feature(x))
                gate=torch.sigmoid(self.gate(x))
                return torch.nn.functional.silu(feat)*gate

        class GatedResidual(torch.nn.Module):
            def __init__(self,c:int,d:int):
                super().__init__()
                self.g1=GatedConv(c,c,d)
                self.g2=GatedConv(c,c,1)
            def forward(self,x):
                return x+0.7*self.g2(self.g1(x))

        class Net(torch.nn.Module):
            def __init__(self,cin:int,cout:int):
                super().__init__()
                self.stem=GatedConv(cin,64,1)
                self.body=torch.nn.Sequential(
                    GatedResidual(64,1), GatedResidual(64,2),
                    GatedResidual(64,4), GatedResidual(64,8),
                )
                self.fuse=torch.nn.Sequential(
                    GatedConv(64,48,1),
                    torch.nn.Conv2d(48,cout,1),
                )
                self.out_channels=cout
            def forward(self,x):
                return self.fuse(self.body(self.stem(x)))

        self.model=Net(input_channels,outputs).to(self.device)

    def fit(self,fold_data:list[tuple[np.ndarray,np.ndarray,np.ndarray]],seed:int,epochs:int=22)->None:
        torch=self.torch; rng=np.random.default_rng(seed)
        samples=[]; patch=96
        for fi,(inp,target,mask) in enumerate(fold_data):
            centers=np.argwhere(np.any(mask>0.5,axis=0))
            if centers.size==0: continue
            take=min(1100,centers.shape[0])
            choice=centers[rng.choice(centers.shape[0],take,replace=False)]
            samples.extend((fi,int(y),int(x)) for y,x in choice)
        if not samples: return
        rng.shuffle(samples)
        opt=torch.optim.AdamW(self.model.parameters(),lr=1.1e-3,weight_decay=4e-4)
        best=None; best_loss=float("inf"); patience=0
        for epoch in range(epochs):
            rng.shuffle(samples); self.model.train(); losses=[]
            for start in range(0,len(samples),5):
                batch=samples[start:start+5]; xs=[]; ys=[]; ms=[]
                for fi,y,x in batch:
                    inp,target,mask=fold_data[fi]; half=patch//2
                    pad=((0,0),(half,half),(half,half))
                    ip=np.pad(inp,pad,mode="reflect"); tp=np.pad(target,pad,mode="reflect"); mp=np.pad(mask,pad,mode="constant")
                    y0=y; x0=x
                    xs.append(ip[:,y0:y0+patch,x0:x0+patch]); ys.append(tp[:,y0:y0+patch,x0:x0+patch]); ms.append(mp[:,y0:y0+patch,x0:x0+patch])
                bx=torch.as_tensor(np.stack(xs),dtype=torch.float32,device=self.device)
                by=torch.as_tensor(np.stack(ys),dtype=torch.float32,device=self.device)
                bm=torch.as_tensor(np.stack(ms),dtype=torch.float32,device=self.device)
                opt.zero_grad(set_to_none=True); pred=self.model(bx)
                diff=torch.nn.functional.smooth_l1_loss(pred,by,reduction="none",beta=0.035)
                data_loss=(diff*bm).sum()/bm.sum().clamp_min(1.0)
                gx_p=pred[:,:,:,1:]-pred[:,:,:,:-1]; gx_t=by[:,:,:,1:]-by[:,:,:,:-1]; mx=bm[:,:,:,1:]*bm[:,:,:,:-1]
                gy_p=pred[:,:,1:,:]-pred[:,:,:-1,:]; gy_t=by[:,:,1:,:]-by[:,:,:-1,:]; my=bm[:,:,1:,:]*bm[:,:,:-1,:]
                grad_loss=((torch.abs(gx_p-gx_t)*mx).sum()+(torch.abs(gy_p-gy_t)*my).sum())/(mx.sum()+my.sum()).clamp_min(1.0)
                lap_p=(pred[:,:-2,1:-1] if False else None)
                center_p=pred[:,:,1:-1,1:-1]
                center_t=by[:,:,1:-1,1:-1]
                lap_pred=(pred[:,:,1:-1,:-2]+pred[:,:,1:-1,2:]+pred[:,:,:-2,1:-1]+pred[:,:,2:,1:-1]-4.0*center_p)
                lap_true=(by[:,:,1:-1,:-2]+by[:,:,1:-1,2:]+by[:,:,:-2,1:-1]+by[:,:,2:,1:-1]-4.0*center_t)
                lap_mask=bm[:,:,1:-1,1:-1]
                curvature_loss=(torch.abs(lap_pred-lap_true)*lap_mask).sum()/lap_mask.sum().clamp_min(1.0)

                if pred.shape[1] > 1:
                    pair_pred=pred[:,1:]-pred[:,:-1]
                    pair_true=by[:,1:]-by[:,:-1]
                    pair_mask=bm[:,1:]*bm[:,:-1]
                    pair_loss=(torch.abs(pair_pred-pair_true)*pair_mask).sum()/pair_mask.sum().clamp_min(1.0)
                else:
                    pair_loss=torch.zeros((),device=self.device)
                loss=data_loss+0.14*grad_loss+0.045*curvature_loss+0.055*pair_loss
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(),2.5); opt.step(); losses.append(float(loss.item()))
            epoch_loss=float(np.mean(losses)) if losses else float("inf")
            if epoch_loss<best_loss-1.0e-5:
                best_loss=epoch_loss; best={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}; patience=0
            else:
                patience+=1
                if patience>=5: break
        if best is not None: self.model.load_state_dict(best)

    def predict_array(self,channels:list[np.ndarray],tile:int=256,overlap:int=64)->np.ndarray:
        torch=self.torch; h,w=channels[0].shape; outputs=self.model.out_channels
        result=np.zeros((outputs,h,w),dtype=np.float32); weights=np.zeros((h,w),dtype=np.float32)
        step=max(32,tile-overlap); win1=np.hanning(tile).astype(np.float32); win=np.outer(win1,win1); win=np.maximum(win,0.03)
        self.model.eval()
        with torch.no_grad():
            for y0 in range(0,h,step):
                y1=min(h,y0+tile); y0=max(0,y1-tile)
                for x0 in range(0,w,step):
                    x1=min(w,x0+tile); x0=max(0,x1-tile)
                    arr=np.stack([c[y0:y1,x0:x1] for c in channels])[None]
                    pred=self.model(torch.as_tensor(arr,dtype=torch.float32,device=self.device)).squeeze(0).detach().cpu().numpy()
                    local=win[:y1-y0,:x1-x0]
                    result[:,y0:y1,x0:x1]+=pred*local[None]
                    weights[y0:y1,x0:x1]+=local
                    if x1==w: break
                if y1==h: break
        return result/np.maximum(weights[None],1e-6)

    def predict_native(
        self, shape: tuple[int, int], provider: Any, tile: int = 224, overlap: int = 64,
    ) -> np.ndarray:
        torch = self.torch; h, w = shape; outputs = self.model.out_channels
        result = np.zeros((outputs, h, w), dtype=np.float32); weights = np.zeros((h, w), dtype=np.float32)
        step = max(32, tile-overlap); win1 = np.hanning(tile).astype(np.float32); win = np.maximum(np.outer(win1, win1), 0.03)
        self.model.eval()
        with torch.no_grad():
            for y0 in range(0, h, step):
                y1 = min(h, y0+tile); y0 = max(0, y1-tile)
                for x0 in range(0, w, step):
                    x1 = min(w, x0+tile); x0 = max(0, x1-tile)
                    channels = provider(y0, y1, x0, x1)
                    arr = np.stack(channels)[None]
                    pred = self.model(torch.as_tensor(arr, dtype=torch.float32, device=self.device)).squeeze(0).detach().cpu().numpy()
                    local = win[:y1-y0, :x1-x0]
                    result[:, y0:y1, x0:x1] += pred * local[None]
                    weights[y0:y1, x0:x1] += local
                    if x1 == w: break
                if y1 == h: break
        return result / np.maximum(weights[None], 1.0e-6)


class _ReducedRankRidge:

    def __init__(self, alpha: float = 1.0, max_rank: int = 5):
        self.alpha=alpha
        self.max_rank=max_rank
        self.center: np.ndarray | None=None
        self.components: np.ndarray | None=None
        self.model: Ridge | None=None
    def fit(self,x:np.ndarray,y:np.ndarray)->None:
        self.center=np.mean(y,axis=0).astype(np.float32)
        centered=y-self.center
        _u,s,vt=np.linalg.svd(centered,full_matrices=False)
        explained=np.cumsum(s*s)/max(float(np.sum(s*s)),1.0e-12)
        rank=int(np.searchsorted(explained,0.992)+1)
        rank=max(1,min(rank,self.max_rank,y.shape[1]))
        self.components=vt[:rank].astype(np.float32)
        scores=centered@self.components.T
        self.model=Ridge(alpha=self.alpha,fit_intercept=True)
        self.model.fit(x,scores)
    def predict(self,x:np.ndarray)->np.ndarray:
        if self.model is None or self.components is None or self.center is None:
            raise RuntimeError("Reduced-rank model is not fitted")
        scores=np.asarray(self.model.predict(x),dtype=np.float32)
        if scores.ndim == 1:
            scores=scores[:,None]
        return (scores@self.components+self.center).astype(np.float32)


def _fit_tabular(x:np.ndarray,y:np.ndarray,seed:int)->dict[str,Any]:
    models:dict[str,Any]={}
    ridge=Ridge(alpha=max(0.06*x.shape[1],0.8),fit_intercept=True)
    ridge.fit(x,y)
    models["joint_ridge"]=ridge

    rng=np.random.default_rng(seed)
    if x.shape[0]>42000:
        idx=rng.choice(x.shape[0],42000,replace=False); xb=x[idx]; yb=y[idx]
    else:
        xb=x; yb=y

    try:
        latent=_ReducedRankRidge(alpha=max(0.05*x.shape[1],0.7),max_rank=5)
        latent.fit(xb,yb)
        models["joint_dineof_latent"]=latent
    except Exception:
        pass

    trees=ExtraTreesRegressor(
        n_estimators=60, max_depth=19, min_samples_leaf=20, max_features=0.62,
        bootstrap=False, n_jobs=-1, random_state=seed,
    )
    trees.fit(xb,yb)
    models["joint_extra_trees"]=trees
    return models


def _predict_tabular(model:Any,channels:list[np.ndarray],chunk:int=150000)->np.ndarray:
    n=channels[0].size; out=[]
    for start in range(0,n,chunk):
        idx=np.arange(start,min(n,start+chunk),dtype=np.int64)
        out.append(np.asarray(model.predict(_matrix_from_channels(channels,idx)),dtype=np.float32))
    pred=np.vstack(out)
    return pred.T.reshape((pred.shape[1],)+channels[0].shape)


def _zone_masks(train:np.ndarray, hidden:np.ndarray)->dict[str,np.ndarray]:
    dist=distance_transform_edt(~train).astype(np.float32)
    d=dist[hidden]
    if d.size==0: return {"near":hidden,"middle":np.zeros_like(hidden),"far":np.zeros_like(hidden)}
    q50,q80=np.percentile(d,[50,80])
    return {"near":hidden&(dist<=q50),"middle":hidden&(dist>q50)&(dist<=q80),"far":hidden&(dist>q80)}


def _score_metric(m:dict[str,float],scale:float)->float:
    return m["normalized_p80"]+0.32*m["normalized_p95"]+0.10*abs(m["bias"])/max(scale,1e-6)+0.08*max(0.0,0.45-m.get("r2",0.0))


def joint_refine_surfaces(
    surface_values:list[np.ndarray], known_masks:list[np.ndarray], base_values:list[np.ndarray],
    feature_arrays:list[np.ndarray], feature_names:list[str], robust_scales:list[float], surface_names:list[str],
    *, preferred_feature_rows:list[list[dict[str,Any]]] | None=None, seed:int=1977, max_dim:int=760,
    max_features:int=24, max_rows_per_fold:int=26000, allow_neural:bool=True, use_gpu:bool=True,
) -> JointRefinementResult:
    if len(surface_values)<2 or not feature_arrays:
        return JointRefinementResult(base_values,{"applied":False,"reason":"Недостаточно поверхностей или трансформант"})
    shape=_coarse_shape(surface_values[0].shape,max_dim); rng=np.random.default_rng(seed)
    work_values=[]; work_known=[]; work_bases=[]
    for values,known,base in zip(surface_values,known_masks,base_values):
        v,k=_downsample_surface(values,known,shape); work_values.append(v); work_known.append(k); work_bases.append(_resize(base,shape,1).astype(np.float32))
    known_count=np.sum(np.stack(work_known),axis=0)
    required=max(2,int(math.ceil(0.82*len(work_known))))
    reference=known_count>=required
    if np.count_nonzero(reference)<10000:
        reference=np.logical_and.reduce(work_known)
    folds=_make_joint_folds(reference)
    train_folds=[f for f in folds if f["split"]=="train"]; valid_folds=[f for f in folds if f["split"]=="valid"]
    if not train_folds or not valid_folds:
        return JointRefinementResult(base_values,{"applied":False,"reason":"Не удалось сформировать совместные пространственные folds","work_shape":list(shape)})
    work_features=[_downsample_feature(a,shape) for a in feature_arrays]
    selected,selection_rows=_select_features(work_values,work_known,work_features,feature_names,max_features,preferred_feature_rows)
    if len(selected)<4:
        return JointRefinementResult(base_values,{"applied":False,"reason":"Недостаточно устойчивых совместных признаков","selected_features":[feature_names[i] for i in selected]})
    selected_work=[work_features[i] for i in selected]; stats=_feature_stats(selected_work)
    medians=[float(np.nanmedian(v[k])) for v,k in zip(work_values,work_known)]
    scales=[max(float(s),1e-6) for s in robust_scales]
    train_x=[]; train_y=[]; cnn_train_data=[]; fold_rows=[]
    for fold_no,fold in enumerate(train_folds):
        fold_bases=[]
        valid_common=fold["hidden"].copy()
        for s,(v,k) in enumerate(zip(work_values,work_known)):
            train=k & ~fold["hidden"]; valid_common &= k
            fold_bases.append(_canonical_base(v,train,seed+31*fold_no+s))
        ref_train=reference & ~fold["hidden"]
        channels=_input_channels(fold_bases,ref_train,selected_work,stats,medians,scales)
        idx=np.flatnonzero(valid_common.ravel())
        if idx.size>max_rows_per_fold: idx=rng.choice(idx,max_rows_per_fold,replace=False)
        x=_matrix_from_channels(channels,idx)
        y=np.column_stack([((v.ravel()[idx]-b.ravel()[idx])/scale).astype(np.float32) for v,b,scale in zip(work_values,fold_bases,scales)])
        y=np.clip(y,-0.9,0.9); train_x.append(x); train_y.append(y)
        target=np.stack([np.clip((v-b)/scale,-0.9,0.9) for v,b,scale in zip(work_values,fold_bases,scales)]).astype(np.float32)
        mask=np.stack([(valid_common & k).astype(np.float32) for k in work_known])
        cnn_train_data.append((np.stack(channels).astype(np.float32),target,mask))
        fold_rows.append({"name":fold["name"],"samples":int(idx.size),"split":"train"})
    x_train=np.vstack(train_x); y_train=np.vstack(train_y)
    if x_train.shape[0]>160000:
        idx=rng.choice(x_train.shape[0],160000,replace=False); x_train=x_train[idx]; y_train=y_train[idx]
    tabular=_fit_tabular(x_train,y_train,seed)
    cnn=None
    try:
        import torch
        if allow_neural and use_gpu and torch.cuda.is_available():
            cnn=_JointCNN(cnn_train_data[0][0].shape[0],len(surface_values),seed,True); cnn.fit(cnn_train_data,seed)
    except Exception:
        cnn=None
    candidate_names=list(tabular)
    validation_store=[]
    for fold_no,fold in enumerate(valid_folds):
        fold_bases=[]; valid_common=fold["hidden"].copy()
        for s,(v,k) in enumerate(zip(work_values,work_known)):
            train=k & ~fold["hidden"]; valid_common &= k
            fold_bases.append(_canonical_base(v,train,seed+500+31*fold_no+s))
        ref_train=reference & ~fold["hidden"]
        channels=_input_channels(fold_bases,ref_train,selected_work,stats,medians,scales)
        predictions={name:_predict_tabular(model,channels) for name,model in tabular.items()}
        if cnn is not None:
            predictions["joint_gated_cnn"]=cnn.predict_array(channels)
            if "joint_gated_cnn" not in candidate_names:
                candidate_names.append("joint_gated_cnn")
            parts=[]; weights=[]
            if "joint_extra_trees" in predictions:
                parts.append(predictions["joint_extra_trees"]); weights.append(0.34)
            if "joint_dineof_latent" in predictions:
                parts.append(predictions["joint_dineof_latent"]); weights.append(0.22)
            parts.append(predictions["joint_gated_cnn"]); weights.append(0.44)
            total=float(sum(weights))
            predictions["joint_masked_hybrid"]=sum(w*p for w,p in zip(weights,parts))/total
            if "joint_masked_hybrid" not in candidate_names:
                candidate_names.append("joint_masked_hybrid")
        if "joint_dineof_latent" in predictions and "joint_ridge" in predictions:
            predictions["joint_deepkriging_latent"]=0.58*predictions["joint_dineof_latent"]+0.42*predictions["joint_ridge"]
            if "joint_deepkriging_latent" not in candidate_names:
                candidate_names.append("joint_deepkriging_latent")
        validation_store.append({"fold":fold,"bases":fold_bases,"predictions":predictions,"valid_common":valid_common,"train":ref_train})
        fold_rows.append({"name":fold["name"],"samples":int(np.count_nonzero(valid_common)),"split":"valid"})
    surface_diags=[]; accepted_any=False; chosen_plans=[]
    sigma_options=(0.0,1.0,2.2,4.0)
    alpha_options=(0.25,0.45,0.65,0.85,1.0)
    for s,(name,scale) in enumerate(zip(surface_names,scales)):
        truth_chunks=[]; base_chunks=[]; fold_ids=[]; zone_ids=[]
        candidate_chunks={c:{sig:[] for sig in sigma_options} for c in candidate_names}
        for fi,row in enumerate(validation_store):
            hidden=row["valid_common"] & work_known[s]
            truth=work_values[s][hidden]; base=row["bases"][s][hidden]
            truth_chunks.append(truth); base_chunks.append(base); fold_ids.append(np.full(truth.size,fi,dtype=np.int16))
            zones=_zone_masks(row["train"],hidden); zid=np.full(truth.size,2,dtype=np.int8)
            flat_hidden=np.flatnonzero(hidden.ravel()); pos={int(idx):p for p,idx in enumerate(flat_hidden)}
            for zi,zname in enumerate(("near","middle","far")):
                zflat=np.flatnonzero(zones[zname].ravel())
                for idx in zflat:
                    p=pos.get(int(idx))
                    if p is not None: zid[p]=zi
            zone_ids.append(zid)
            for c in candidate_names:
                corr=row["predictions"][c][s]
                for sig in sigma_options:
                    sm=gaussian_filter(corr,sig) if sig>0 else corr
                    candidate_chunks[c][sig].append(sm[hidden])
        truth_all=np.concatenate(truth_chunks); base_all=np.concatenate(base_chunks); fold_all=np.concatenate(fold_ids); zone_all=np.concatenate(zone_ids)
        base_metric=_metric(truth_all,base_all,scale)
        base_worst=max(_metric(truth_all[fold_all==fi],base_all[fold_all==fi],scale)["normalized_p80"] for fi in range(len(valid_folds)))
        best_global=None
        for c in candidate_names:
            for sig in sigma_options:
                corr=np.concatenate(candidate_chunks[c][sig])
                for alpha in alpha_options:
                    pred=base_all+np.float32(alpha*scale)*corr
                    met=_metric(truth_all,pred,scale)
                    worst=max(_metric(truth_all[fold_all==fi],pred[fold_all==fi],scale)["normalized_p80"] for fi in range(len(valid_folds)))
                    score=_score_metric(met,scale)+0.18*worst
                    if best_global is None or score<best_global["score"]:
                        best_global={"candidate":c,"sigma":sig,"alpha":alpha,"metric":met,"worst":worst,"score":score,"corr":corr}
        zone_plan={}
        combined=base_all.copy()
        for zi,zname in enumerate(("near","middle","far")):
            select=zone_all==zi
            base_zone=_metric(truth_all[select],base_all[select],scale) if np.count_nonzero(select)>100 else base_metric
            best_zone={"candidate":"base","sigma":0.0,"alpha":0.0,"metric":base_zone,"score":_score_metric(base_zone,scale)}
            for c in candidate_names:
                for sig in sigma_options:
                    corr=np.concatenate(candidate_chunks[c][sig])
                    for alpha in alpha_options:
                        pred=base_all[select]+np.float32(alpha*scale)*corr[select]
                        met=_metric(truth_all[select],pred,scale)
                        score=_score_metric(met,scale)
                        if score<best_zone["score"]:
                            best_zone={"candidate":c,"sigma":sig,"alpha":alpha,"metric":met,"score":score,"corr":corr}
            gain=(base_zone["normalized_p80"]-best_zone["metric"]["normalized_p80"])/max(base_zone["normalized_p80"],1e-9)
            threshold={"near":0.02,"middle":0.035,"far":0.05}[zname]
            tail_ok=best_zone["metric"]["normalized_p95"]<=base_zone["normalized_p95"]*(1.02 if zname!="far" else 1.005)
            if gain<threshold or not tail_ok:
                best_zone={"candidate":"base","sigma":0.0,"alpha":0.0,"metric":base_zone,"score":_score_metric(base_zone,scale)}
            else:
                combined[select]=base_all[select]+np.float32(best_zone["alpha"]*scale)*best_zone["corr"][select]
            zone_plan[zname]={k:(float(v) if isinstance(v,(float,np.floating)) else v) for k,v in best_zone.items() if k not in ("corr","metric","score")}
            zone_plan[zname]["validation"]=best_zone["metric"]
            zone_plan[zname]["gain_percent"]=float(max(0.0,gain)*100.0) if best_zone["candidate"]!="base" else 0.0


        raw_delta=(combined-base_all).astype(np.float32)
        safe_choice=None
        shrink_options=(1.0,0.90,0.80,0.70,0.60,0.50,0.40,0.30,0.25,0.20,0.15,0.10,0.075,0.05)
        for shrink in shrink_options:
            pred=base_all+np.float32(shrink)*raw_delta
            met=_metric(truth_all,pred,scale)
            worst=max(_metric(truth_all[fold_all==fi],pred[fold_all==fi],scale)["normalized_p80"] for fi in range(len(valid_folds)))
            local_gain=(base_metric["normalized_p80"]-met["normalized_p80"])/max(base_metric["normalized_p80"],1e-9)
            tail_ok_local=met["normalized_p95"]<=base_metric["normalized_p95"]*1.0125
            worst_ok_local=worst<=base_worst*1.015
            bias_ok_local=abs(met["bias"])<=max(abs(base_metric["bias"])*1.20,0.030*scale)
            if local_gain>=0.025 and tail_ok_local and worst_ok_local and bias_ok_local:
                score=_score_metric(met,scale)+0.22*worst+0.003*shrink
                row={"shrink":float(shrink),"metric":met,"worst":float(worst),"gain":float(local_gain),
                     "tail_ok":bool(tail_ok_local),"worst_ok":bool(worst_ok_local),"bias_ok":bool(bias_ok_local),"score":float(score)}
                if safe_choice is None or row["score"]<safe_choice["score"]:
                    safe_choice=row
        accepted=safe_choice is not None and any(z["candidate"]!="base" for z in zone_plan.values())
        route_mode="global_safe_crossfit" if accepted else "base"
        if accepted:
            safe_shrink=float(safe_choice["shrink"])
            for zname in ("near","middle","far"):
                zone_plan[zname]["raw_alpha"]=float(zone_plan[zname].get("alpha",0.0))
                zone_plan[zname]["alpha"]=float(zone_plan[zname].get("alpha",0.0))*safe_shrink
                zone_plan[zname]["safe_shrink"]=safe_shrink
            refined_metric=safe_choice["metric"]
            refined_worst=float(safe_choice["worst"])
            gain=float(safe_choice["gain"])
            tail_ok=bool(safe_choice["tail_ok"])
            worst_ok=bool(safe_choice["worst_ok"])
            bias_ok=bool(safe_choice["bias_ok"])
        else:
            safe_shrink=0.0
            refined_metric=base_metric
            refined_worst=float(base_worst)
            gain=0.0
            tail_ok=True
            worst_ok=True
            bias_ok=True
        accepted_any|=accepted
        chosen_plans.append(zone_plan if accepted else {z:{"candidate":"base","sigma":0.0,"alpha":0.0,"raw_alpha":0.0,"safe_shrink":0.0,"gain_percent":0.0} for z in ("near","middle","far")})
        surface_diags.append({
            "surface":name,"applied":bool(accepted),"base_validation":base_metric,"refined_validation":refined_metric,
            "base_worst_fold_normalized_p80":float(base_worst),"refined_worst_fold_normalized_p80":float(refined_worst),
            "validation_gain_percent":float(gain*100.0),"tail_gate":bool(tail_ok),"worst_fold_gate":bool(worst_ok),"bias_gate":bool(bias_ok),
            "safe_crossfit_shrink":float(safe_shrink),"acceptance_policy":"global_safe_crossfit_with_mask_aware_experts",
            "zone_plan":zone_plan,"routing_mode":route_mode,
        })
    if not accepted_any:
        return JointRefinementResult(base_values,{"applied":False,"reason":"Совместная модель не прошла независимый no-regression gate","work_shape":list(shape),"selected_feature_indices":selected,"selected_features":[feature_names[i] for i in selected],"feature_selection":selection_rows,"folds":fold_rows,"surfaces":surface_diags,"available_models":candidate_names})

    all_x=[]; all_y=[]; cnn_all=[]
    for fold_no,fold in enumerate(folds):
        fold_bases=[]; valid_common=fold["hidden"].copy()
        for s,(v,k) in enumerate(zip(work_values,work_known)):
            train=k & ~fold["hidden"]; valid_common &= k
            fold_bases.append(_canonical_base(v,train,seed+900+31*fold_no+s))
        ref_train=reference & ~fold["hidden"]
        channels=_input_channels(fold_bases,ref_train,selected_work,stats,medians,scales)
        idx=np.flatnonzero(valid_common.ravel())
        if idx.size>max_rows_per_fold: idx=rng.choice(idx,max_rows_per_fold,replace=False)
        all_x.append(_matrix_from_channels(channels,idx))
        all_y.append(np.column_stack([np.clip((v.ravel()[idx]-b.ravel()[idx])/scale,-0.9,0.9) for v,b,scale in zip(work_values,fold_bases,scales)]).astype(np.float32))
        target=np.stack([np.clip((v-b)/scale,-0.9,0.9) for v,b,scale in zip(work_values,fold_bases,scales)]).astype(np.float32)
        mask=np.stack([(valid_common&k).astype(np.float32) for k in work_known])
        cnn_all.append((np.stack(channels).astype(np.float32),target,mask))
    final_x=np.vstack(all_x); final_y=np.vstack(all_y)
    if final_x.shape[0]>190000:
        idx=rng.choice(final_x.shape[0],190000,replace=False); final_x=final_x[idx]; final_y=final_y[idx]
    final_tabular=_fit_tabular(final_x,final_y,seed+11)
    final_cnn=None
    try:
        import torch
        if cnn is not None and torch.cuda.is_available():
            final_cnn=_JointCNN(cnn_all[0][0].shape[0],len(surface_values),seed+11,True); final_cnn.fit(cnn_all,seed+11,epochs=14)
    except Exception:
        final_cnn=None
    selected_full=[]
    for i in selected:
        arr=np.asarray(feature_arrays[i],dtype=np.float32); selected_full.append(arr if np.isfinite(arr).all() else _nearest_fill(arr,np.isfinite(arr)))
    full_stats=stats
    ref_full=np.sum(np.stack(known_masks),axis=0)>=required
    native_medians=[float(np.nanmedian(v[k])) for v,k in zip(surface_values,known_masks)]
    native_context=_native_context(base_values,ref_full,native_medians,scales)
    native_predictions={}
    needed_candidates={row.get("candidate","base") for plan in chosen_plans for row in plan.values()}
    if "joint_masked_hybrid" in needed_candidates:
        needed_candidates.update({"joint_extra_trees","joint_dineof_latent","joint_gated_cnn"})
    if "joint_deepkriging_latent" in needed_candidates:
        needed_candidates.update({"joint_dineof_latent","joint_ridge"})
    tabular_needed={name:model for name,model in final_tabular.items() if name in needed_candidates}
    total_size=surface_values[0].size
    chunk_outputs={name:[] for name in tabular_needed}
    if tabular_needed:
        for start in range(0,total_size,140000):
            idx=np.arange(start,min(total_size,start+140000),dtype=np.int64)
            matrix=_native_matrix_chunk(idx,surface_values[0].shape,base_values,ref_full,selected_full,full_stats,native_medians,scales,native_context)
            for model_name,model in tabular_needed.items():
                chunk_outputs[model_name].append(np.asarray(model.predict(matrix),dtype=np.float32))
        for model_name,chunks in chunk_outputs.items():
            pred=np.vstack(chunks)
            native_predictions[model_name]=pred.T.reshape((pred.shape[1],)+surface_values[0].shape)
    if final_cnn is not None and ({"joint_gated_cnn","joint_masked_hybrid"} & needed_candidates):
        provider=lambda y0,y1,x0,x1:_native_tile_channels(y0,y1,x0,x1,surface_values[0].shape,base_values,ref_full,selected_full,full_stats,native_medians,scales,native_context)
        native_predictions["joint_gated_cnn"]=final_cnn.predict_native(surface_values[0].shape,provider,tile=224,overlap=64)
    if "joint_masked_hybrid" in needed_candidates and "joint_gated_cnn" in native_predictions:
        parts=[]; weights=[]
        if "joint_extra_trees" in native_predictions:
            parts.append(native_predictions["joint_extra_trees"]); weights.append(0.34)
        if "joint_dineof_latent" in native_predictions:
            parts.append(native_predictions["joint_dineof_latent"]); weights.append(0.22)
        parts.append(native_predictions["joint_gated_cnn"]); weights.append(0.44)
        total=float(sum(weights))
        native_predictions["joint_masked_hybrid"]=sum(w*p for w,p in zip(weights,parts))/total
    if "joint_deepkriging_latent" in needed_candidates and "joint_dineof_latent" in native_predictions and "joint_ridge" in native_predictions:
        native_predictions["joint_deepkriging_latent"]=0.58*native_predictions["joint_dineof_latent"]+0.42*native_predictions["joint_ridge"]
    outputs=[]
    for s,(values,known,base,scale,plan,diag) in enumerate(zip(surface_values,known_masks,base_values,scales,chosen_plans,surface_diags)):
        if not diag["applied"]:
            outputs.append(base); continue
        distance=distance_transform_edt(~known).astype(np.float32); d=distance[~known]
        q50,q80,q92=[float(v) for v in np.percentile(d,[50,80,92])] if d.size else (1.0,2.0,3.0)
        from .continuous_routing import distance_weights
        zones=distance_weights(distance,q50,q80)
        correction=np.zeros_like(base,dtype=np.float32)
        native_factor=max(surface_values[0].shape)/max(shape)
        for zname,zmask in zones.items():
            row=plan[zname]; candidate=row.get("candidate","base")
            if candidate=="base" or candidate not in native_predictions: continue
            corr=native_predictions[candidate][s]
            sigma=float(row.get("sigma",0.0))*native_factor
            if sigma>0.05: corr=gaussian_filter(corr,sigma)
            correction+=zmask*np.float32(row.get("alpha",0.0)*scale)*corr

        support=np.exp(-np.maximum(0.0,distance-q92)/max(q92*1.45,1.0)).astype(np.float32)
        train_limit=max(0.035*scale,float(np.percentile(np.abs(final_y[:,s])*scale,99.0))*1.10)
        correction=np.clip(correction,-train_limit,train_limit)*support
        correction=gaussian_filter(correction,max(0.0,0.45*native_factor)).astype(np.float32)
        out=(base+correction).astype(np.float32); out[known]=values[known]
        outputs.append(out)
        diag["native_correction_p80"]=float(np.percentile(np.abs(correction[~known]),80)) if (~known).any() else 0.0
        diag["native_correction_p95"]=float(np.percentile(np.abs(correction[~known]),95)) if (~known).any() else 0.0
        diag["native_correction_limit"]=float(train_limit)
    diagnostics={
        "applied":True,"method":"mask_aware_deepkriging_kcn_ensemble","work_shape":list(shape),
        "selected_feature_indices":selected,"selected_features":[feature_names[i] for i in selected],"feature_selection":selection_rows,
        "folds":fold_rows,"available_models":candidate_names,"gpu_patch_model":bool(cnn is not None),"surfaces":surface_diags,
    }
    return JointRefinementResult(outputs,diagnostics)


def self_test() -> dict[str, Any]:
    ny, nx = 120, 150
    yy, xx = np.indices((ny, nx), dtype=np.float32)
    xn = xx / float(nx - 1); yn = yy / float(ny - 1)
    latent1 = np.sin(3*np.pi*xn)*np.cos(2.2*np.pi*yn) + 0.5*np.sin(7*np.pi*(xn+0.3*yn))
    latent2 = np.exp(-((xn-0.65)**2+(yn-0.35)**2)/0.02) - 0.7*np.exp(-((xn-0.25)**2+(yn-0.7)**2)/0.03)
    trend = 1.5*xn - 0.8*yn + 0.4*xn*yn
    rng = np.random.default_rng(123)
    features = [
        (latent1 + 0.04*rng.normal(size=latent1.shape)).astype(np.float32),
        (latent2 + 0.04*rng.normal(size=latent2.shape)).astype(np.float32),
        gaussian_filter(latent1, 2).astype(np.float32), gaussian_filter(latent2, 4).astype(np.float32),
        np.gradient(latent1, axis=1).astype(np.float32), np.gradient(latent1, axis=0).astype(np.float32),
        trend.astype(np.float32), np.sin(2*np.pi*xn).astype(np.float32), np.cos(2*np.pi*yn).astype(np.float32),
    ]
    feature_names = [f"gravity_feature_{i}" if i < 6 else f"magnetic_feature_{i}" for i in range(len(features))]
    truths = [
        (1000+200*i+(300+40*i)*trend+(180+20*i)*latent1+(120-10*i)*latent2+20*np.sin((i+1)*np.pi*xn)).astype(np.float32)
        for i in range(4)
    ]
    known = ((xn < 0.72-0.12*(yn-0.5)**2) & (xn > 0.05+0.08*yn) & (yn > 0.08) & (yn < 0.92))
    known &= ~((xn > 0.52) & (xn < 0.62) & (yn > 0.68))
    values = [np.where(known, truth, np.nan).astype(np.float32) for truth in truths]
    masks = [known.copy() for _ in truths]
    bases = [_canonical_base(value, mask, 100+i) for i, (value, mask) in enumerate(zip(values, masks))]
    scales = [_robust_scale(truth, known) for truth in truths]
    result = joint_refine_surfaces(
        values, masks, bases, features, feature_names, scales, [f"surface_{i}" for i in range(4)],
        seed=42, max_dim=120, max_features=8, max_rows_per_fold=2500, allow_neural=False, use_gpu=False,
    )
    if not result.diagnostics.get("applied"):
        raise AssertionError(f"Joint self-test was not accepted: {result.diagnostics.get('reason')}")
    rows = []
    for truth, base, refined, scale in zip(truths, bases, result.values, scales):
        before = _metric(truth[~known], base[~known], scale)
        after = _metric(truth[~known], refined[~known], scale)
        if after["normalized_p80"] >= before["normalized_p80"] * 0.78:
            raise AssertionError("Joint self-test external improvement is insufficient")
        if not np.array_equal(refined[known], truth[known]):
            raise AssertionError("Known cells were modified")
        rows.append({"base_normalized_p80": before["normalized_p80"], "refined_normalized_p80": after["normalized_p80"]})
    payload = {
        "status": "OK", "method": result.diagnostics.get("method"),
        "selected_features": result.diagnostics.get("selected_features"), "external_metrics": rows,
    }
    print(__import__("json").dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return payload


if __name__ == "__main__":
    self_test()
