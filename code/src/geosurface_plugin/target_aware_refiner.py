from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from .joint_surface_refiner import (
    _canonical_base,
    _coarse_shape,
    _downsample_feature,
    _downsample_surface,
    _make_joint_folds,
    _metric,
    _resize,
    _zone_masks,
)


@dataclass
class TargetAwareResult:
    values: list[np.ndarray]
    diagnostics: dict[str, Any]


class _WeightedLatentRidge:
    def __init__(self, alpha: float = 2.0, rank: int = 5):
        self.alpha = float(alpha)
        self.rank = int(rank)
        self.center: np.ndarray | None = None
        self.components: np.ndarray | None = None
        self.model: Ridge | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        if sample_weight is None:
            w = np.ones(y.shape[0], dtype=np.float64)
        else:
            w = np.asarray(sample_weight, dtype=np.float64)
        w = np.maximum(w, 1.0e-6)
        self.center = np.average(y, axis=0, weights=w).astype(np.float32)
        centered = y - self.center
        weighted = centered * np.sqrt(w / np.mean(w))[:, None]
        _u, s, vt = np.linalg.svd(weighted, full_matrices=False)
        explained = np.cumsum(s * s) / max(float(np.sum(s * s)), 1.0e-12)
        rank = int(np.searchsorted(explained, 0.995) + 1)
        rank = max(1, min(rank, self.rank, y.shape[1]))
        self.components = vt[:rank].astype(np.float32)
        scores = centered @ self.components.T
        self.model = Ridge(alpha=self.alpha, fit_intercept=True)
        self.model.fit(x, scores, sample_weight=w)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.model is None or self.components is None or self.center is None:
            raise RuntimeError("Latent model is not fitted")
        score = np.asarray(self.model.predict(x), dtype=np.float32)
        if score.ndim == 1:
            score = score[:, None]
        return (score @ self.components + self.center).astype(np.float32)


class _ThicknessRidge:
    def __init__(self, order: list[int], alpha: float = 2.0):
        self.order = list(order)
        self.model = Ridge(alpha=float(alpha), fit_intercept=True)

    def _encode(self, y: np.ndarray) -> np.ndarray:
        ordered = y[:, self.order]
        encoded = np.empty_like(ordered)
        encoded[:, 0] = ordered[:, 0]
        encoded[:, 1:] = ordered[:, 1:] - ordered[:, :-1]
        return encoded

    def _decode(self, encoded: np.ndarray) -> np.ndarray:
        ordered = np.cumsum(encoded, axis=1)
        out = np.empty_like(ordered)
        out[:, self.order] = ordered
        return out

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        self.model.fit(x, self._encode(y), sample_weight=sample_weight)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._decode(np.asarray(self.model.predict(x), dtype=np.float32)).astype(np.float32)


class _AdaptedForest:
    def __init__(self, outputs: int, seed: int):
        self.model = ExtraTreesRegressor(
            n_estimators=72, max_depth=20, min_samples_leaf=16,
            max_features=0.72, bootstrap=False, n_jobs=-1, random_state=seed,
        )

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        self.model.fit(x, y, sample_weight=sample_weight)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(x), dtype=np.float32)


class _SpatialMoERidge:


    def __init__(self, outputs: int, alpha: float = 1.4, grid: int = 3, bandwidth: float = 0.42):
        self.outputs = int(outputs)
        self.alpha = float(alpha)
        self.grid = int(grid)
        self.bandwidth = float(bandwidth)
        self.centers = [(float(x), float(y)) for y in np.linspace(0.0, 1.0, grid) for x in np.linspace(0.0, 1.0, grid)]
        self.models: list[Ridge] = []

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        base_w = np.ones(x.shape[0], dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        xn = x[:, 0].astype(np.float64)
        yn = x[:, 1].astype(np.float64)
        self.models = []
        for cx, cy in self.centers:
            local = np.exp(-0.5 * ((xn - cx) ** 2 + (yn - cy) ** 2) / (self.bandwidth ** 2))
            weights = np.maximum(1.0e-4, base_w * local)
            model = Ridge(alpha=self.alpha, fit_intercept=True)
            model.fit(x, y, sample_weight=weights)
            self.models.append(model)

    def predict(self, x: np.ndarray) -> np.ndarray:
        xn = x[:, 0].astype(np.float64)
        yn = x[:, 1].astype(np.float64)
        result = np.zeros((x.shape[0], self.outputs), dtype=np.float64)
        norm = np.zeros(x.shape[0], dtype=np.float64)
        for (cx, cy), model in zip(self.centers, self.models):
            gate = np.exp(-0.5 * ((xn - cx) ** 2 + (yn - cy) ** 2) / (self.bandwidth ** 2))
            result += gate[:, None] * np.asarray(model.predict(x), dtype=np.float64)
            norm += gate
        return (result / np.maximum(norm[:, None], 1.0e-8)).astype(np.float32)


def _standardized_features(
    features: list[np.ndarray], reference: np.ndarray,
) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    arrays: list[np.ndarray] = []
    stats: list[tuple[float, float]] = []
    for arr in features:
        sample = np.asarray(arr[reference], dtype=np.float64)
        if sample.size == 0:
            med, scale = 0.0, 1.0
        else:
            med = float(np.median(sample))
            q10, q90 = np.percentile(sample, [10.0, 90.0])
            scale = float(q90 - q10)
            if not math.isfinite(scale) or scale < 1.0e-8:
                scale = float(np.std(sample))
            scale = max(scale, 1.0e-6)
        arrays.append(np.clip((arr - med) / scale, -5.0, 5.0).astype(np.float32))
        stats.append((med, scale))
    return arrays, stats


def _spatial_bases(shape: tuple[int, int]) -> list[np.ndarray]:
    ny, nx = shape
    yy, xx = np.indices(shape, dtype=np.float32)
    xn = xx / max(nx - 1, 1)
    yn = yy / max(ny - 1, 1)
    bases: list[np.ndarray] = []
    for grid, sigma in ((3, 0.34), (5, 0.21)):
        for cy in np.linspace(0.0, 1.0, grid):
            for cx in np.linspace(0.0, 1.0, grid):
                r2 = (xn - cx) ** 2 + (yn - cy) ** 2
                bases.append(np.exp(-0.5 * r2 / (sigma * sigma)).astype(np.float32))
    return bases


def _geometry(reference: np.ndarray) -> dict[str, np.ndarray | float]:
    ny, nx = reference.shape
    yy, xx = np.indices(reference.shape, dtype=np.float32)
    xn = xx / max(nx - 1, 1)
    yn = yy / max(ny - 1, 1)
    distance = distance_transform_edt(~reference).astype(np.float32)
    d = distance[~reference]
    q92 = float(np.percentile(d, 92.0)) if d.size else 1.0
    return {
        "xn": xn,
        "yn": yn,
        "distance": distance,
        "dn": np.clip(distance / max(q92, 1.0), 0.0, 3.0).astype(np.float32),
        "q92": q92,
    }


def _aoa_reliability(
    zfeatures: list[np.ndarray], reference: np.ndarray, seed: int,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    if not zfeatures:
        reliability = np.ones(reference.shape, dtype=np.float32)
        return reliability, {"enabled": False, "reason": "no features"}, {}
    matrix = np.column_stack([z.ravel() for z in zfeatures]).astype(np.float32)
    known_idx = np.flatnonzero(reference.ravel())
    target_idx = np.flatnonzero((~reference).ravel())
    rng = np.random.default_rng(seed)
    if known_idx.size > 30000:
        known_sample = rng.choice(known_idx, 30000, replace=False)
    else:
        known_sample = known_idx
    if target_idx.size > 30000:
        target_sample = rng.choice(target_idx, 30000, replace=False)
    else:
        target_sample = target_idx
    if known_sample.size < 100 or target_sample.size < 100:
        reliability = np.ones(reference.shape, dtype=np.float32)
        return reliability, {"enabled": False, "reason": "insufficient source/target samples"}, {}

    fit_rows = np.concatenate([known_sample, target_sample])
    n_components = max(1, min(6, matrix.shape[1]))
    pca = PCA(n_components=n_components, whiten=True, random_state=seed)
    pca.fit(matrix[fit_rows])
    source_pca = pca.transform(matrix[known_sample]).astype(np.float32)
    cluster_count = max(16, min(192, int(math.sqrt(source_pca.shape[0]))))
    clusters = MiniBatchKMeans(
        n_clusters=cluster_count, batch_size=4096, n_init=3, max_iter=120,
        random_state=seed, reassignment_ratio=0.01,
    )
    clusters.fit(source_pca)
    source_labels = clusters.predict(source_pca)
    source_delta = source_pca - clusters.cluster_centers_[source_labels]
    self_dist = np.sqrt(np.sum(source_delta * source_delta, axis=1))
    threshold = max(float(np.percentile(self_dist, 99.0)), 1.0e-5)
    distances = np.empty(matrix.shape[0], dtype=np.float32)
    for start in range(0, matrix.shape[0], 70000):
        part = pca.transform(matrix[start:start + 70000]).astype(np.float32)
        labels = clusters.predict(part)
        delta = part - clusters.cluster_centers_[labels]
        distances[start:start + part.shape[0]] = np.sqrt(np.sum(delta * delta, axis=1))
    ratio = distances / threshold
    reliability = np.maximum(0.12, 1.0 / (1.0 + (ratio / 2.2) ** 3)).reshape(reference.shape).astype(np.float32)
    reliability[reference] = 1.0


    domain_idx = np.concatenate([known_sample, target_sample])
    domain_y = np.concatenate([
        np.zeros(known_sample.size, dtype=np.int8),
        np.ones(target_sample.size, dtype=np.int8),
    ])
    domain_x = pca.transform(matrix[domain_idx]).astype(np.float32)
    classifier = LogisticRegression(
        C=0.65, max_iter=250, class_weight="balanced", solver="lbfgs", random_state=seed,
    )
    classifier.fit(domain_x, domain_y)
    context = {
        "pca": pca,
        "domain_classifier": classifier,
        "matrix": matrix,
        "source_count": int(known_sample.size),
        "target_count": int(target_sample.size),
    }
    diag = {
        "enabled": True,
        "pca_components": int(n_components),
        "distance_threshold": float(threshold),
        "prototype_count": int(cluster_count),
        "target_inside_aoa_fraction": float(np.mean(reliability.ravel()[target_idx] >= 0.5)) if target_idx.size else 1.0,
        "target_high_confidence_fraction": float(np.mean(reliability.ravel()[target_idx] >= 0.8)) if target_idx.size else 1.0,
        "target_median_reliability": float(np.median(reliability.ravel()[target_idx])) if target_idx.size else 1.0,
    }
    return reliability, diag, context


def _importance_weights(indices: np.ndarray, aoa_context: dict[str, Any]) -> np.ndarray:
    if not aoa_context:
        return np.ones(indices.size, dtype=np.float32)
    pca: PCA = aoa_context["pca"]
    classifier: LogisticRegression = aoa_context["domain_classifier"]
    matrix: np.ndarray = aoa_context["matrix"]
    p = classifier.predict_proba(pca.transform(matrix[indices]))[:, 1]
    odds = p / np.maximum(1.0 - p, 1.0e-4)
    ratio = float(aoa_context["source_count"]) / max(float(aoa_context["target_count"]), 1.0)
    weights = np.clip(odds * ratio, 0.20, 5.0)
    weights /= max(float(np.mean(weights)), 1.0e-6)
    return weights.astype(np.float32)


def _design_arrays(
    bases: list[np.ndarray], zfeatures: list[np.ndarray], reference: np.ndarray,
    medians: list[float], scales: list[float], aoa: np.ndarray, spatial_bases: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    geom = _geometry(reference)
    xn = geom["xn"]
    yn = geom["yn"]
    dn = geom["dn"]
    compact: list[np.ndarray] = [
        xn, yn,
        np.sin(2.0 * np.pi * xn).astype(np.float32), np.cos(2.0 * np.pi * xn).astype(np.float32),
        np.sin(2.0 * np.pi * yn).astype(np.float32), np.cos(2.0 * np.pi * yn).astype(np.float32),
        dn, dn * dn, aoa,
    ]
    compact.extend(zfeatures)
    for base, med, scale in zip(bases, medians, scales):
        z = np.clip((base - med) / max(scale, 1.0e-6), -5.0, 5.0).astype(np.float32)
        compact.extend([
            z,
            (gaussian_filter(z, 1.1) - gaussian_filter(z, 3.8)).astype(np.float32),
        ])
    svc = list(compact)
    svc.extend(spatial_bases)
    interaction_bases = spatial_bases[:9]
    for feature in zfeatures[: min(7, len(zfeatures))]:
        svc.extend([(feature * basis).astype(np.float32) for basis in interaction_bases])
    return compact, svc


def _matrix(arrays: list[np.ndarray], indices: np.ndarray) -> np.ndarray:
    return np.column_stack([arr.ravel()[indices] for arr in arrays]).astype(np.float32)


def _fit_models(
    x_svc: np.ndarray, x_compact: np.ndarray, y: np.ndarray, weights: np.ndarray,
    order: list[int], seed: int,
) -> dict[str, Any]:
    alpha = max(1.0, 0.018 * x_svc.shape[1])
    svc = Ridge(alpha=alpha, fit_intercept=True)
    svc.fit(x_svc, y, sample_weight=weights)
    latent = _WeightedLatentRidge(alpha=alpha * 0.85, rank=min(5, y.shape[1]))
    latent.fit(x_svc, y, weights)
    thickness = _ThicknessRidge(order, alpha=alpha * 1.05)
    thickness.fit(x_svc, y, weights)
    boost = _AdaptedForest(y.shape[1], seed)
    boost.fit(x_compact, y, weights)
    spatial_moe = _SpatialMoERidge(y.shape[1], alpha=max(0.9, 0.035 * x_compact.shape[1]), grid=3, bandwidth=0.42)
    spatial_moe.fit(x_compact, y, weights)
    return {
        "target_svc": svc,
        "target_latent_svc": latent,
        "target_thickness_svc": thickness,
        "target_adapted_forest": boost,
        "target_spatial_moe": spatial_moe,
    }


def _predict_models(
    models: dict[str, Any], compact: list[np.ndarray], svc: list[np.ndarray], shape: tuple[int, int],
    chunk: int = 65000,
) -> dict[str, np.ndarray]:
    n = compact[0].size
    outputs = {name: [] for name in models}
    for start in range(0, n, chunk):
        idx = np.arange(start, min(n, start + chunk), dtype=np.int64)
        xc = _matrix(compact, idx)
        xs = _matrix(svc, idx)
        for name, model in models.items():
            x = xc if name in {"target_adapted_forest", "target_spatial_moe"} else xs
            outputs[name].append(np.asarray(model.predict(x), dtype=np.float32))
    result: dict[str, np.ndarray] = {}
    for name, parts in outputs.items():
        pred = np.vstack(parts)
        result[name] = pred.T.reshape((pred.shape[1],) + shape)
    result["target_hybrid"] = (
        0.26 * result["target_svc"]
        + 0.18 * result["target_latent_svc"]
        + 0.22 * result["target_thickness_svc"]
        + 0.14 * result["target_adapted_forest"]
        + 0.20 * result["target_spatial_moe"]
    ).astype(np.float32)
    result["target_moe_hybrid"] = (
        0.42 * result["target_spatial_moe"]
        + 0.25 * result["target_thickness_svc"]
        + 0.18 * result["target_latent_svc"]
        + 0.15 * result["target_adapted_forest"]
    ).astype(np.float32)
    return result


def _guide_weights(zfeatures: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    if not zfeatures:
        shape = (1, 1)
        return np.ones(shape, dtype=np.float32), np.ones(shape, dtype=np.float32)
    selected = zfeatures[: min(8, len(zfeatures))]
    dh = np.mean(np.stack([(z[:, 1:] - z[:, :-1]) ** 2 for z in selected]), axis=0)
    dv = np.mean(np.stack([(z[1:, :] - z[:-1, :]) ** 2 for z in selected]), axis=0)
    scale_h = max(float(np.percentile(dh, 70.0)), 1.0e-4)
    scale_v = max(float(np.percentile(dv, 70.0)), 1.0e-4)
    wh = np.exp(-dh / (2.0 * scale_h)).astype(np.float32)
    wv = np.exp(-dv / (2.0 * scale_v)).astype(np.float32)
    return np.clip(wh, 0.02, 1.0), np.clip(wv, 0.02, 1.0)


def _guided_smooth(
    source: np.ndarray, zfeatures: list[np.ndarray], iterations: int = 7, fidelity: float = 0.58,
) -> np.ndarray:
    wh, wv = _guide_weights(zfeatures)
    out = source.astype(np.float32).copy()
    anchor = source.astype(np.float32)
    for _ in range(iterations):
        numerator = np.zeros_like(out)
        denominator = np.zeros_like(out)
        numerator[:, :, :-1] += wh[None] * out[:, :, 1:]
        denominator[:, :, :-1] += wh[None]
        numerator[:, :, 1:] += wh[None] * out[:, :, :-1]
        denominator[:, :, 1:] += wh[None]
        numerator[:, :-1, :] += wv[None] * out[:, 1:, :]
        denominator[:, :-1, :] += wv[None]
        numerator[:, 1:, :] += wv[None] * out[:, :-1, :]
        denominator[:, 1:, :] += wv[None]
        neighbor = numerator / np.maximum(denominator, 1.0e-6)
        out = (fidelity * anchor + (1.0 - fidelity) * neighbor).astype(np.float32)
    return out


def _candidate_score(metric: dict[str, float], worst: float) -> float:
    return (
        float(metric["normalized_p80"])
        + 0.34 * float(metric["normalized_p95"])
        + 0.10 * abs(float(metric.get("bias", 0.0)))
        + 0.22 * float(worst)
        + 0.08 * max(0.0, 0.45 - float(metric.get("r2", 0.0)))
    )


def target_aware_refine_surfaces(
    surface_values: list[np.ndarray],
    known_masks: list[np.ndarray],
    base_values: list[np.ndarray],
    feature_arrays: list[np.ndarray],
    feature_names: list[str],
    scales: list[float],
    surface_names: list[str],
    selected_feature_indices: list[int] | None = None,
    seed: int = 4517,
    max_dim: int = 660,
    max_features: int = 16,
    max_rows_per_fold: int = 18000,
) -> TargetAwareResult:
    if len(surface_values) < 2 or len(feature_arrays) < 1:
        return TargetAwareResult(base_values, {"applied": False, "reason": "Недостаточно поверхностей или трансформант"})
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
    required = max(2, int(math.ceil(0.82 * len(work_known))))
    reference = known_count >= required
    common = np.logical_and.reduce(work_known)
    if np.count_nonzero(common) < 5000:
        common = reference.copy()
    folds = _make_joint_folds(reference)
    train_folds = [f for f in folds if f.get("split") == "train"]
    valid_folds = [f for f in folds if f.get("split") == "valid"]
    if not train_folds or not valid_folds:
        return TargetAwareResult(base_values, {"applied": False, "reason": "Не удалось сформировать независимые пространственные folds", "work_shape": list(shape)})

    selected = [int(i) for i in (selected_feature_indices or []) if 0 <= int(i) < len(feature_arrays)]
    if not selected:
        selected = list(range(min(max_features, len(feature_arrays))))
    selected = selected[:max_features]
    selected_work_raw = [_downsample_feature(feature_arrays[i], shape) for i in selected]
    zfeatures, stats = _standardized_features(selected_work_raw, reference)
    aoa, aoa_diag, aoa_context = _aoa_reliability(zfeatures, reference, seed)
    spatial_bases = _spatial_bases(shape)
    medians = [float(np.nanmedian(v[k])) for v, k in zip(work_values, work_known)]
    order = list(np.argsort(medians))
    rng = np.random.default_rng(seed)

    train_svc: list[np.ndarray] = []
    train_compact: list[np.ndarray] = []
    train_y: list[np.ndarray] = []
    train_w: list[np.ndarray] = []
    fold_rows: list[dict[str, Any]] = []
    for fi, fold in enumerate(train_folds):
        fold_bases: list[np.ndarray] = []
        hidden_common = fold["hidden"] & common
        for s, (values, known, current_base) in enumerate(zip(work_values, work_known, work_bases)):
            train_mask = known & ~fold["hidden"]
            canonical = _canonical_base(values, train_mask, seed + 101 * fi + s)
            emulated = current_base.copy()
            emulated[fold["hidden"]] = canonical[fold["hidden"]]
            fold_bases.append(emulated)
        ref_train = reference & ~fold["hidden"]
        compact, svc = _design_arrays(fold_bases, zfeatures, ref_train, medians, scales, aoa, spatial_bases)
        idx = np.flatnonzero(hidden_common.ravel())
        if idx.size > max_rows_per_fold:
            idx = rng.choice(idx, max_rows_per_fold, replace=False)
        if idx.size < 300:
            continue
        y = np.column_stack([
            np.clip((v.ravel()[idx] - b.ravel()[idx]) / max(scale, 1.0e-6), -1.1, 1.1)
            for v, b, scale in zip(work_values, fold_bases, scales)
        ]).astype(np.float32)
        train_svc.append(_matrix(svc, idx))
        train_compact.append(_matrix(compact, idx))
        train_y.append(y)
        train_w.append(_importance_weights(idx, aoa_context))
        fold_rows.append({"name": fold["name"], "split": "train", "samples": int(idx.size)})
    if not train_y:
        return TargetAwareResult(base_values, {"applied": False, "reason": "Нет обучающих псевдопропусков", "work_shape": list(shape)})
    x_svc = np.vstack(train_svc)
    x_compact = np.vstack(train_compact)
    y_train = np.vstack(train_y)
    weights = np.concatenate(train_w)
    if y_train.shape[0] > 115000:
        idx = rng.choice(y_train.shape[0], 115000, replace=False)
        x_svc, x_compact, y_train, weights = x_svc[idx], x_compact[idx], y_train[idx], weights[idx]
    models = _fit_models(x_svc, x_compact, y_train, weights, order, seed)

    validation_store: list[dict[str, Any]] = []
    candidate_names = [
        "target_svc", "target_latent_svc", "target_thickness_svc",
        "target_adapted_forest", "target_spatial_moe", "target_hybrid", "target_moe_hybrid", "target_guided_hybrid",
    ]
    for fi, fold in enumerate(valid_folds):
        fold_bases = []
        hidden_common = fold["hidden"] & common
        for s, (values, known, current_base) in enumerate(zip(work_values, work_known, work_bases)):
            train_mask = known & ~fold["hidden"]
            canonical = _canonical_base(values, train_mask, seed + 701 + 101 * fi + s)
            emulated = current_base.copy()
            emulated[fold["hidden"]] = canonical[fold["hidden"]]
            fold_bases.append(emulated)
        ref_train = reference & ~fold["hidden"]
        compact, svc = _design_arrays(fold_bases, zfeatures, ref_train, medians, scales, aoa, spatial_bases)
        predictions = _predict_models(models, compact, svc, shape)
        predictions["target_guided_hybrid"] = _guided_smooth(predictions["target_moe_hybrid"], zfeatures)
        validation_store.append({
            "fold": fold,
            "bases": fold_bases,
            "hidden": hidden_common,
            "train": ref_train,
            "predictions": predictions,
        })
        fold_rows.append({"name": fold["name"], "split": "valid", "samples": int(np.count_nonzero(hidden_common))})

    surface_diags: list[dict[str, Any]] = []
    plans: list[dict[str, dict[str, Any]]] = []
    accepted_any = False
    alpha_options = (0.25, 0.40, 0.55, 0.70, 0.85, 1.0)
    for s, (name, scale) in enumerate(zip(surface_names, scales)):
        truth_parts: list[np.ndarray] = []
        base_parts: list[np.ndarray] = []
        fold_parts: list[np.ndarray] = []
        zone_parts: list[np.ndarray] = []
        aoa_parts: list[np.ndarray] = []
        candidate_parts: dict[str, list[np.ndarray]] = {c: [] for c in candidate_names}
        for fi, row in enumerate(validation_store):
            hidden = row["hidden"] & work_known[s]
            if np.count_nonzero(hidden) == 0:
                continue
            truth_parts.append(work_values[s][hidden])
            base_parts.append(row["bases"][s][hidden])
            fold_parts.append(np.full(np.count_nonzero(hidden), fi, dtype=np.int16))
            zones = _zone_masks(row["train"], hidden)
            zid = np.full(np.count_nonzero(hidden), 2, dtype=np.int8)
            flat_hidden = np.flatnonzero(hidden.ravel())
            lookup = {int(v): i for i, v in enumerate(flat_hidden)}
            for zi, zname in enumerate(("near", "middle", "far")):
                for v in np.flatnonzero(zones[zname].ravel()):
                    pos = lookup.get(int(v))
                    if pos is not None:
                        zid[pos] = zi
            zone_parts.append(zid)
            aoa_parts.append(aoa[hidden])
            for c in candidate_names:
                candidate_parts[c].append(row["predictions"][c][s][hidden])
        if not truth_parts:
            surface_diags.append({"surface": name, "applied": False, "reason": "Нет независимой валидации"})
            plans.append({z: {"candidate": "base", "alpha": 0.0} for z in ("near", "middle", "far")})
            continue
        truth = np.concatenate(truth_parts)
        base = np.concatenate(base_parts)
        fold_id = np.concatenate(fold_parts)
        zone_id = np.concatenate(zone_parts)
        aoa_values = np.concatenate(aoa_parts)
        base_metric = _metric(truth, base, scale)
        base_worst = max(
            _metric(truth[fold_id == fi], base[fold_id == fi], scale)["normalized_p80"]
            for fi in np.unique(fold_id)
        )
        zone_plan: dict[str, dict[str, Any]] = {}
        combined = base.copy()
        for zi, zname in enumerate(("near", "middle", "far")):
            select = zone_id == zi
            if np.count_nonzero(select) < 200:
                zone_plan[zname] = {"candidate": "base", "alpha": 0.0, "gain_percent": 0.0}
                continue
            base_zone = _metric(truth[select], base[select], scale)
            best = {"candidate": "base", "alpha": 0.0, "metric": base_zone, "score": _candidate_score(base_zone, base_zone["normalized_p80"])}
            exponent = {"near": 0.45, "middle": 0.80, "far": 1.15}[zname]
            reliability = np.power(np.clip(aoa_values[select], 0.20, 1.0), exponent)
            for candidate in candidate_names:
                corr = np.concatenate(candidate_parts[candidate])
                for alpha in alpha_options:
                    pred = base[select] + np.float32(alpha * scale) * corr[select] * reliability
                    metric = _metric(truth[select], pred, scale)
                    score = _candidate_score(metric, metric["normalized_p80"])
                    if score < best["score"]:
                        best = {"candidate": candidate, "alpha": float(alpha), "metric": metric, "score": score, "corr": corr}
            gain = (base_zone["normalized_p80"] - best["metric"]["normalized_p80"]) / max(base_zone["normalized_p80"], 1.0e-9)
            threshold = {"near": 0.012, "middle": 0.020, "far": 0.030}[zname]
            tail_ok = best["metric"]["normalized_p95"] <= base_zone["normalized_p95"] * (1.018 if zname != "far" else 1.008)
            if best["candidate"] == "base" or gain < threshold or not tail_ok:
                zone_plan[zname] = {"candidate": "base", "alpha": 0.0, "gain_percent": 0.0, "validation": base_zone}
            else:
                combined[select] = base[select] + np.float32(best["alpha"] * scale) * best["corr"][select] * reliability
                zone_plan[zname] = {
                    "candidate": best["candidate"],
                    "alpha": float(best["alpha"]),
                    "gain_percent": float(gain * 100.0),
                    "validation": best["metric"],
                    "aoa_exponent": float(exponent),
                }
        raw_delta = combined - base
        safe_choice = None
        for shrink in (1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.075, 0.05):
            pred = base + np.float32(shrink) * raw_delta
            metric = _metric(truth, pred, scale)
            worst = max(
                _metric(truth[fold_id == fi], pred[fold_id == fi], scale)["normalized_p80"]
                for fi in np.unique(fold_id)
            )
            gain = (base_metric["normalized_p80"] - metric["normalized_p80"]) / max(base_metric["normalized_p80"], 1.0e-9)
            tail_ok = metric["normalized_p95"] <= base_metric["normalized_p95"] * 1.010
            worst_ok = worst <= base_worst * 1.010
            bias_ok = abs(metric["bias"]) <= max(abs(base_metric["bias"]) * 1.15, 0.025 * scale)
            if gain >= 0.018 and tail_ok and worst_ok and bias_ok:
                score = _candidate_score(metric, worst) + 0.002 * shrink
                row = {"shrink": float(shrink), "metric": metric, "worst": float(worst), "gain": float(gain), "score": float(score)}
                if safe_choice is None or row["score"] < safe_choice["score"]:
                    safe_choice = row
        accepted = safe_choice is not None and any(v.get("candidate") != "base" for v in zone_plan.values())
        if accepted:
            shrink = float(safe_choice["shrink"])
            for zname in zone_plan:
                zone_plan[zname]["raw_alpha"] = float(zone_plan[zname].get("alpha", 0.0))
                zone_plan[zname]["alpha"] = float(zone_plan[zname].get("alpha", 0.0)) * shrink
                zone_plan[zname]["safe_shrink"] = shrink
            refined = safe_choice["metric"]
            worst_ref = safe_choice["worst"]
            gain_percent = safe_choice["gain"] * 100.0
        else:
            shrink = 0.0
            refined = base_metric
            worst_ref = base_worst
            gain_percent = 0.0
            zone_plan = {z: {"candidate": "base", "alpha": 0.0, "raw_alpha": 0.0, "safe_shrink": 0.0, "gain_percent": 0.0} for z in ("near", "middle", "far")}
        accepted_any |= accepted
        plans.append(zone_plan)
        surface_diags.append({
            "surface": name,
            "applied": bool(accepted),
            "base_validation": base_metric,
            "refined_validation": refined,
            "base_worst_fold_normalized_p80": float(base_worst),
            "refined_worst_fold_normalized_p80": float(worst_ref),
            "validation_gain_percent": float(gain_percent),
            "safe_crossfit_shrink": float(shrink),
            "zone_plan": zone_plan,
            "acceptance_policy": "target_domain_aoa_crossfit_no_regression",
        })
    if not accepted_any:
        return TargetAwareResult(base_values, {
            "applied": False,
            "reason": "Target-aware модели не прошли независимый no-regression gate",
            "method": "aoa_domain_adapted_multiscale_svc",
            "work_shape": list(shape),
            "selected_feature_indices": selected,
            "selected_features": [feature_names[i] for i in selected],
            "aoa": aoa_diag,
            "folds": fold_rows,
            "available_models": candidate_names,
            "surfaces": surface_diags,
        })


    all_folds = folds
    all_svc: list[np.ndarray] = []
    all_compact: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    for fi, fold in enumerate(all_folds):
        fold_bases = []
        hidden_common = fold["hidden"] & common
        for s, (values, known, current_base) in enumerate(zip(work_values, work_known, work_bases)):
            train_mask = known & ~fold["hidden"]
            canonical = _canonical_base(values, train_mask, seed + 1701 + 101 * fi + s)
            emulated = current_base.copy()
            emulated[fold["hidden"]] = canonical[fold["hidden"]]
            fold_bases.append(emulated)
        compact, svc = _design_arrays(fold_bases, zfeatures, reference & ~fold["hidden"], medians, scales, aoa, spatial_bases)
        idx = np.flatnonzero(hidden_common.ravel())
        if idx.size > max_rows_per_fold:
            idx = rng.choice(idx, max_rows_per_fold, replace=False)
        if idx.size < 200:
            continue
        all_svc.append(_matrix(svc, idx))
        all_compact.append(_matrix(compact, idx))
        all_y.append(np.column_stack([
            np.clip((v.ravel()[idx] - b.ravel()[idx]) / max(scale, 1.0e-6), -1.1, 1.1)
            for v, b, scale in zip(work_values, fold_bases, scales)
        ]).astype(np.float32))
        all_w.append(_importance_weights(idx, aoa_context))
    final_svc = np.vstack(all_svc)
    final_compact = np.vstack(all_compact)
    final_y = np.vstack(all_y)
    final_w = np.concatenate(all_w)
    if final_y.shape[0] > 145000:
        idx = rng.choice(final_y.shape[0], 145000, replace=False)
        final_svc, final_compact, final_y, final_w = final_svc[idx], final_compact[idx], final_y[idx], final_w[idx]
    final_models = _fit_models(final_svc, final_compact, final_y, final_w, order, seed + 19)


    compact_work, svc_work = _design_arrays(work_bases, zfeatures, reference, medians, scales, aoa, spatial_bases)
    work_predictions = _predict_models(final_models, compact_work, svc_work, shape)
    work_predictions["target_guided_hybrid"] = _guided_smooth(work_predictions["target_moe_hybrid"], zfeatures)


    native_aoa = np.clip(_resize(aoa, surface_values[0].shape, 1), 0.0, 1.0).astype(np.float32)
    correction: list[np.ndarray] = []
    for s, (plan, scale, known) in enumerate(zip(plans, scales, known_masks)):
        work_distance = distance_transform_edt(~work_known[s]).astype(np.float32)
        wd = work_distance[~work_known[s]]
        wq50, wq80 = [float(v) for v in np.percentile(wd, [50.0, 80.0])] if wd.size else (1.0, 2.0)
        from .continuous_routing import distance_weights
        work_zones = distance_weights(work_distance,wq50,wq80)
        work_corr = np.zeros(shape, dtype=np.float32)
        for zname, exponent in (("near", 0.45), ("middle", 0.80), ("far", 1.15)):
            row = plan[zname]
            candidate = row.get("candidate", "base")
            alpha = float(row.get("alpha", 0.0))
            if candidate == "base" or alpha <= 0.0 or candidate not in work_predictions:
                continue
            gate = np.power(np.clip(aoa, 0.20, 1.0), exponent)
            zmask = work_zones[zname]
            work_corr += zmask * np.float32(alpha * scale) * work_predictions[candidate][s] * gate
        native_corr = _resize(work_corr, surface_values[0].shape, 1).astype(np.float32)


        native_corr *= np.power(np.clip(native_aoa, 0.20, 1.0), 0.35).astype(np.float32)
        correction.append(native_corr)

    outputs: list[np.ndarray] = []
    residual_limits = [
        max(0.030 * scale, float(np.percentile(np.abs(final_y[:, s]) * scale, 99.0)) * 1.06)
        for s, scale in enumerate(scales)
    ]
    for s, (values, known, base, scale, diag) in enumerate(zip(surface_values, known_masks, base_values, scales, surface_diags)):
        if not diag.get("applied"):
            outputs.append(base)
            continue
        distance = distance_transform_edt(~known).astype(np.float32)
        d = distance[~known]
        q92 = float(np.percentile(d, 92.0)) if d.size else 1.0
        support = np.exp(-np.maximum(0.0, distance - q92) / max(1.55 * q92, 1.0)).astype(np.float32)
        corr = np.clip(correction[s], -residual_limits[s], residual_limits[s]) * support
        corr = gaussian_filter(corr, 0.55).astype(np.float32)
        out = (base + corr).astype(np.float32)
        out[known] = values[known]
        outputs.append(out)
        diag["native_correction_p80"] = float(np.percentile(np.abs(corr[~known]), 80.0)) if np.any(~known) else 0.0
        diag["native_correction_p95"] = float(np.percentile(np.abs(corr[~known]), 95.0)) if np.any(~known) else 0.0
        diag["native_correction_limit"] = float(residual_limits[s])
        diag["aoa_target_median_reliability"] = float(aoa_diag.get("target_median_reliability", 1.0))

    return TargetAwareResult(outputs, {
        "applied": True,
        "method": "target_domain_aoa_multiscale_svc_graph_coregionalization",
        "work_shape": list(shape),
        "selected_feature_indices": selected,
        "selected_features": [feature_names[i] for i in selected],
        "aoa": aoa_diag,
        "folds": fold_rows,
        "available_models": candidate_names,
        "domain_adaptation": {
            "method": "logistic_density_ratio_importance_weighting",
            "weight_min": 0.20,
            "weight_max": 5.0,
        },
        "spatial_model": {
            "method": "multiscale_spatially_varying_coefficients",
            "coarse_basis_count": int(len(spatial_bases)),
            "feature_interaction_count": int(min(7, len(zfeatures)) * min(9, len(spatial_bases))),
        },
        "graph_regularization": {
            "method": "feature_guided_harmonic_smoothing",
            "iterations": 7,
        },
        "surfaces": surface_diags,
    })


def self_test() -> dict[str, Any]:
    ny, nx = 118, 154
    yy, xx = np.indices((ny, nx), dtype=np.float32)
    xn = xx / float(nx - 1)
    yn = yy / float(ny - 1)
    f1 = np.sin(3.0 * np.pi * xn) * np.cos(2.0 * np.pi * yn)
    f2 = np.exp(-((xn - 0.70) ** 2 + (yn - 0.35) ** 2) / 0.018)
    f3 = np.sin(8.0 * np.pi * (xn + 0.20 * yn))
    domain = 0.5 + 0.45 * np.tanh(4.0 * (xn - 0.55))
    truths = [
        (-500.0 - 700.0 * i - 550.0 * xn + 180.0 * yn + (120.0 + 18 * i) * f1 + (80.0 - 5 * i) * f2 + 30.0 * domain * f3).astype(np.float32)
        for i in range(4)
    ]
    boundary = 0.58 + 0.06 * np.sin(2.0 * np.pi * yn)
    known = xn <= boundary
    known_masks = [known.copy() for _ in truths]
    surface_values = [np.where(known, t, np.nan).astype(np.float32) for t in truths]
    base_values = []
    for i, values in enumerate(surface_values):
        base = _canonical_base(values, known, 100 + i)
        base_values.append(base)
    features = [f1.astype(np.float32), f2.astype(np.float32), f3.astype(np.float32), domain.astype(np.float32), xn.astype(np.float32), yn.astype(np.float32)]
    scales = [float(np.percentile(t[known], 95) - np.percentile(t[known], 5)) for t in truths]
    result = target_aware_refine_surfaces(
        surface_values, known_masks, base_values, features,
        [f"feature_{i}" for i in range(len(features))], scales,
        [f"surface_{i}" for i in range(len(truths))],
        list(range(len(features))), seed=44, max_dim=154, max_features=6, max_rows_per_fold=6000,
    )
    rows = []
    for i, (truth, base, refined) in enumerate(zip(truths, base_values, result.values)):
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
