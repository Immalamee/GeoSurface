from __future__ import annotations

from .continuous_routing import distance_weights, distance_levels, sector_weights

from . import ENGINE_BUILD
from .stage1_ray_guard import assess_stage1_rays

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import (
    binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter,
    label, zoom,
)
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures

from .grid_data import (
    GridHeader, GridRecord, choose_target_header, load_project, nearest_fill,
    read_grd, resample_grid, slugify, write_grd,
)
from .local_agent import DEFAULT_MODEL, SearchPlan, fallback_plan, request_plan
from .extrapolation_refiner import refine_extrapolation
from .joint_surface_refiner import joint_refine_surfaces
from .target_aware_refiner import target_aware_refine_surfaces
from .full_stack_refiner import full_stack_refine_surfaces
from .integrated_finalizer import integrated_finalize_surfaces
from .native_boundary_refiner import native_boundary_refine_surfaces
from .sector_crossfit_refiner import sector_crossfit_refine_surfaces
from .interval_thickness_refiner import interval_thickness_refine_surfaces
from .high_confidence_sector_refiner import sector_crossfit_refine_surfaces as high_confidence_sector_refine_surfaces
from .high_confidence_interval_refiner import interval_thickness_refine_surfaces as high_confidence_interval_refine_surfaces
from .artifact_guard import ArtifactGuardSettings, repair_extrapolation_artifacts

SCHEMA = "geosurface.structural_completion"
NODATA = np.nan

ProgressCallback = Callable[[int, int, str], None]
LogCallback = Callable[[str], None]


@dataclass
class Settings:
    joint_stack_enabled: bool = True
    joint_stack_max_dim: int = 550
    joint_stack_trees: int = 40
    joint_stack_training_rows: int = 50000
    joint_stack_jobs: int = 4
    validation_max_dim: int = 460
    model_max_dim: int = 1050
    native_candidate_evaluation: bool = True
    max_features: int = 24
    max_training_samples: int = 180000
    full_resolution_refinement: bool = True
    refinement_max_features: int = 12
    refinement_max_samples: int = 180000
    masked_refinement_max_dim: int = 620
    masked_refinement_max_features: int = 16
    masked_refinement_rows_per_fold: int = 22000
    joint_refinement_enabled: bool = True
    joint_refinement_max_dim: int = 760
    joint_refinement_max_features: int = 24
    joint_refinement_rows_per_fold: int = 26000
    target_aware_refinement_enabled: bool = True
    target_aware_refinement_max_dim: int = 660
    target_aware_refinement_max_features: int = 16
    target_aware_refinement_rows_per_fold: int = 18000
    full_stack_refinement_enabled: bool = True
    full_stack_refinement_max_dim: int = 820
    full_stack_max_features_per_surface: int = 18
    full_stack_rows_per_fold: int = 22000
    full_stack_native_detail: bool = True
    native_boundary_refinement_enabled: bool = True
    native_boundary_max_dim: int = 900
    native_boundary_max_features: int = 6
    native_boundary_rows_per_fold: int = 16000
    sector_crossfit_enabled: bool = True
    sector_crossfit_max_features: int = 18
    sector_crossfit_rows_per_fold: int = 14000
    interval_thickness_refinement_enabled: bool = True
    interval_thickness_max_features: int = 14
    interval_thickness_rows_per_fold: int = 14000
    high_confidence_portfolio_enabled: bool = True
    persistent_champion_vault_enabled: bool = False
    integrated_finalizer_enabled: bool = True
    integrated_finalizer_max_dim: int = 680
    integrated_finalizer_max_features: int = 18
    integrated_finalizer_rows_per_fold: int = 18000
    random_seed: int = 1977
    use_ollama: bool = True
    ollama_model: str = DEFAULT_MODEL
    use_gpu_automatically: bool = True
    enable_neural_candidate: bool = True
    apply_stratigraphy: bool = False
    stratigraphy_plateau_guard_enabled: bool = True
    stratigraphy_max_new_plateau_fraction: float = 0.015
    target_quality: str = "validated"
    min_known_fraction: float = 0.02
    artifact_guard_enabled: bool = True
    seam_guard_enabled: bool = True
    stripe_guard_enabled: bool = True
    seam_guard_width: int = 0
    seam_guard_ratio_trigger: float = 1.35
    stripe_guard_ratio_trigger: float = 1.35

    @classmethod
    def from_dict(cls, row: dict[str, Any] | None) -> "Settings":
        row = row or {}
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in row.items() if k in allowed})


@dataclass
class SurfaceData:
    surface_id: str
    title: str
    path: Path
    order: int
    header: GridHeader
    values: np.ndarray
    known: np.ndarray
    robust_scale: float
    median: float


@dataclass
class FeatureData:
    feature_id: str
    title: str
    role: str
    path: Path
    header: GridHeader
    values: np.ndarray


@dataclass
class Fold:
    name: str
    kind: str
    hidden: np.ndarray
    train: np.ndarray
    sector: int
    weight: float
    representative_depth: float


@dataclass
class Metrics:
    n: int
    mae: float
    p80: float
    p95: float
    rmse: float
    bias: float
    r2: float
    normalized_mae: float
    normalized_p80: float
    normalized_p95: float
    score: float


@dataclass
class CandidateValidation:
    name: str
    metrics: Metrics
    fold_metrics: list[dict[str, Any]]
    distance_metrics: dict[str, dict[str, float]]
    sector_metrics: dict[str, dict[str, float]]
    predictions: list[np.ndarray] = field(default_factory=list, repr=False)


@dataclass
class SelectionPlan:
    default_candidates: list[str]
    default_weights: list[float]
    distance_plans: dict[str, dict[str, Any]]
    sector_plans: dict[str, dict[str, Any]]
    estimated_metrics: Metrics
    selected_candidates: list[str]


@dataclass
class LoadedProject:
    project_path: Path
    input_dir: Path
    output_dir: Path
    target_header: GridHeader
    records: list[GridRecord]
    surfaces: list[SurfaceData]
    features: list[FeatureData]
    settings: Settings
    invalid_inputs: list[dict]


class CancelledError(RuntimeError):
    pass


def _log(message: str, callback: LogCallback | None = None) -> None:
    if callback:
        callback(message)
    else:
        print(message, flush=True)


def _progress(done: int, total: int, message: str, callback: ProgressCallback | None = None) -> None:
    if callback:
        callback(done, total, message)
    else:
        pct = int(round(100 * done / max(total, 1)))
        print(f"[PROGRESS] {pct} {message}", flush=True)


def _check_cancel(cancel_flag: Callable[[], bool] | None) -> None:
    if cancel_flag and cancel_flag():
        raise CancelledError("Расчёт остановлен пользователем")


def _robust_scale(values: np.ndarray, mask: np.ndarray) -> float:
    sample = np.asarray(values[mask], dtype=np.float64)
    if sample.size == 0:
        return 1.0
    q05, q95 = np.percentile(sample, [5.0, 95.0])
    scale = float(q95 - q05)
    if not math.isfinite(scale) or scale < 1.0e-6:
        scale = float(np.std(sample))
    return max(scale, 1.0e-6)


def _metrics(truth: np.ndarray, pred: np.ndarray, scale: float) -> Metrics:
    truth = np.asarray(truth, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    valid = np.isfinite(truth) & np.isfinite(pred)
    truth = truth[valid]
    pred = pred[valid]
    if truth.size == 0:
        inf = float("inf")
        return Metrics(0, inf, inf, inf, inf, inf, -inf, inf, inf, inf, inf)
    error = pred - truth
    absolute = np.abs(error)
    mae = float(np.mean(absolute))
    p80 = float(np.percentile(absolute, 80))
    p95 = float(np.percentile(absolute, 95))
    rmse = float(np.sqrt(np.mean(error * error)))
    bias = float(np.mean(error))
    r2 = float(r2_score(truth, pred)) if truth.size >= 3 and np.std(truth) > 1.0e-9 else 0.0
    nmae = mae / scale
    np80 = p80 / scale
    np95 = p95 / scale
    score = np80 + 0.28 * np95 + 0.12 * abs(bias) / scale + 0.08 * max(0.0, 0.45 - r2)
    return Metrics(int(truth.size), mae, p80, p95, rmse, bias, r2, nmae, np80, np95, float(score))


def _quality_label(metrics: Metrics, worst_sector_p80: float) -> str:
    if (
        metrics.normalized_p80 <= 0.12 and metrics.normalized_p95 <= 0.27 and
        worst_sector_p80 <= 0.18 and metrics.r2 >= 0.55
    ):
        return "Высокая"
    if (
        metrics.normalized_p80 <= 0.20 and metrics.normalized_p95 <= 0.42 and
        worst_sector_p80 <= 0.30 and metrics.r2 >= 0.20
    ):
        return "Рабочая"
    return "Требует проверки"


def _field_experiment_summary(bundle: "ValidationBundle | None", selection: "SelectionPlan | None") -> dict[str, Any]:

    if bundle is None:
        return {
            "spatial_normalized_p80": 0.0,
            "transform_normalized_p80": None,
            "neural_normalized_p80": None,
            "transform_gain_percent": None,
            "uses_transformants": False,
            "conclusion": "Поверхность уже заполнена; эксперимент экстраполяции не требовался.",
        }
    spatial: list[tuple[str, CandidateValidation]] = []
    transform: list[tuple[str, CandidateValidation]] = []
    neural: list[tuple[str, CandidateValidation]] = []
    for name, validation in bundle.validations.items():
        low = name.lower()
        if low.startswith("feature_") or "neural" in low:
            transform.append((name, validation))
        else:
            spatial.append((name, validation))
        if "neural" in low:
            neural.append((name, validation))
    best_spatial = min((v.metrics.normalized_p80 for _, v in spatial), default=float("inf"))
    best_transform = min((v.metrics.normalized_p80 for _, v in transform), default=float("inf"))
    best_neural = min((v.metrics.normalized_p80 for _, v in neural), default=float("inf"))
    gain = None
    if math.isfinite(best_spatial) and best_spatial > 1.0e-9 and math.isfinite(best_transform):
        gain = 100.0 * (best_spatial - best_transform) / best_spatial
    selected = list(selection.selected_candidates) if selection is not None else []
    uses = any(name.lower().startswith("feature_") or "neural" in name.lower() for name in selected)
    if not math.isfinite(best_transform):
        conclusion = "Трансформанты не вошли в проверенный банк: недостаточно корректных признаков или покрытия."
    elif gain is not None and gain >= 10.0:
        conclusion = "Трансформанты дают подтверждённый прирост на пространственно скрытых областях."
    elif gain is not None and gain >= 2.0:
        conclusion = "Трансформанты дают небольшой подтверждённый прирост; итог требует визуального контроля."
    else:
        conclusion = "На этой поверхности трансформанты не превзошли пространственное продолжение."
    return {
        "spatial_normalized_p80": None if not math.isfinite(best_spatial) else float(best_spatial),
        "transform_normalized_p80": None if not math.isfinite(best_transform) else float(best_transform),
        "neural_normalized_p80": None if not math.isfinite(best_neural) else float(best_neural),
        "transform_gain_percent": None if gain is None else float(gain),
        "uses_transformants": bool(uses),
        "conclusion": conclusion,
    }

def _resize(values: np.ndarray, shape: tuple[int, int], order: int = 1) -> np.ndarray:
    if values.shape == shape:
        return np.asarray(values).copy()
    factors = (shape[0] / values.shape[0], shape[1] / values.shape[1])
    return zoom(np.asarray(values), factors, order=order, mode="nearest", prefilter=order > 1)


def _coarse_shape(shape: tuple[int, int], max_dim: int) -> tuple[int, int]:
    ny, nx = shape
    scale = min(1.0, max_dim / max(ny, nx))
    return max(32, int(round(ny * scale))), max(32, int(round(nx * scale)))


def _downsample_surface(values: np.ndarray, known: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    if values.shape == shape:
        return values.astype(np.float32).copy(), known.copy()
    filled = nearest_fill(values, known)
    val = _resize(filled, shape, order=1).astype(np.float32)
    support = _resize(known.astype(np.float32), shape, order=1)
    coarse_known = support >= 0.55
    val[~coarse_known] = np.nan
    return val, coarse_known


def _downsample_feature(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    finite = np.isfinite(values)
    filled = nearest_fill(values, finite)
    out = _resize(filled, shape, order=1).astype(np.float32)
    return out


def _load_project(project_path: str | Path, log: LogCallback | None = None) -> LoadedProject:
    p = Path(project_path).expanduser().resolve()
    project = load_project(p)
    input_dir = Path(project["input_dir"]).expanduser().resolve()
    output_dir = Path(project.get("output_dir") or input_dir / "Результат_восстановления").expanduser().resolve()
    records = [GridRecord.from_dict(row) for row in project.get("files", [])]
    records = [row for row in records if row.enabled and row.role != "ignore"]
    target_header = choose_target_header(records, project.get("target"))
    settings = Settings.from_dict(project.get("settings"))
    invalid_inputs = list(project.get("scan_invalid_inputs") or [])
    surfaces: list[SurfaceData] = []
    features: list[FeatureData] = []
    for row in records:
        try:
            header, values = read_grd(row.path)
        except (ValueError, OSError) as exc:
            if row.role == "surface":
                raise ValueError(f"Поверхность повреждена: {row.path}: {exc}") from exc
            invalid_inputs.append({"name": Path(row.path).name, "path": row.path, "error": str(exc)})
            _log(f"Повреждён входной GRD: {row.path}: {exc}", log)
            continue
        values = resample_grid(header, values, target_header)
        if row.role == "surface":
            known = np.isfinite(values)
            if known.mean() < settings.min_known_fraction:
                _log(f"Пропущена поверхность {row.name}: слишком мало известных ячеек", log)
                continue
            surfaces.append(SurfaceData(
                surface_id=slugify(row.name), title=row.name, path=Path(row.path), order=row.order,
                header=target_header, values=values.astype(np.float32), known=known,
                robust_scale=_robust_scale(values, known), median=float(np.nanmedian(values)),
            ))
        elif row.role in {"gravity", "magnetic", "auxiliary"}:
            features.append(FeatureData(
                feature_id=slugify(row.name), title=row.name, role=row.role, path=Path(row.path),
                header=target_header, values=values.astype(np.float32),
            ))
    if not surfaces:
        raise ValueError("В проекте не найдено ни одной поверхности")
    surfaces.sort(key=lambda s: (s.order, s.median, s.title.lower()))
    output_dir.mkdir(parents=True, exist_ok=True)
    return LoadedProject(p, input_dir, output_dir, target_header, records, surfaces, features, settings, invalid_inputs)


def _fit_sample_indices(mask: np.ndarray, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    indices = np.flatnonzero(mask)
    if indices.size <= max_samples:
        return indices
    return rng.choice(indices, size=max_samples, replace=False)


def _harmonic_fill(
    values: np.ndarray, known: np.ndarray, iterations: int = 320,
    angle_deg: float = 0.0, anisotropy_ratio: float = 1.0, tolerance: float = 1.0e-3,
) -> np.ndarray:
    if anisotropy_ratio == 1.0:
        from .elliptic_extension import EllipticExtension
        result, diagnostic = EllipticExtension(known).solve(values)
        if not diagnostic["converged"]:
            raise ValueError("Не сошлось гармоническое продолжение")
        return result
    out = nearest_fill(values, known).astype(np.float32)
    unknown = ~known
    if not unknown.any():
        return out
    theta = math.radians(angle_deg)
    direction = np.array([math.sin(theta), math.cos(theta)], dtype=np.float64)
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    weights: list[float] = []
    ratio = float(np.clip(anisotropy_ratio, 0.25, 1.0))
    for dy, dx in offsets:
        vector = np.array([dy, dx], dtype=np.float64)
        vector /= np.linalg.norm(vector)
        alignment = abs(float(np.dot(vector, direction)))
        weight = ratio + (1.0 - ratio) * alignment * alignment
        if dy and dx:
            weight /= math.sqrt(2.0)
        weights.append(weight)
    from .elliptic_extension import EllipticExtension
    stencil=[(dy,dx,w) for (dy,dx),w in zip(offsets,weights)]
    result, diagnostic = EllipticExtension(known,stencil=stencil).solve(values)
    if not diagnostic['converged']:
        raise ValueError('Не сошлось анизотропное продолжение')
    return result


def _raw_trend_prediction(
    values: np.ndarray, known: np.ndarray, degree: int,
    max_samples: int, rng: np.random.Generator,
) -> np.ndarray:
    ny, nx = values.shape
    yy, xx = np.indices(values.shape, dtype=np.float64)
    x = 2.0 * xx / max(nx - 1, 1) - 1.0
    y = 2.0 * yy / max(ny - 1, 1) - 1.0
    coords = np.column_stack((x.ravel(), y.ravel()))
    indices = _fit_sample_indices(known, max_samples, rng)
    poly = PolynomialFeatures(degree=max(1, min(4, degree)), include_bias=True)
    train_x = poly.fit_transform(coords[indices])
    train_y = values.ravel()[indices].astype(np.float64)
    model = Ridge(alpha=1.0e-5 * max(float(np.var(train_y)), 1.0), fit_intercept=False)
    model.fit(train_x, train_y)
    prediction = np.empty(values.size, dtype=np.float32)
    chunk = 250000
    for start in range(0, values.size, chunk):
        end = min(values.size, start + chunk)
        prediction[start:end] = model.predict(poly.transform(coords[start:end])).astype(np.float32)
    return prediction.reshape(values.shape)


def _trend_candidate(
    values: np.ndarray, known: np.ndarray, degree: int,
    max_samples: int, rng: np.random.Generator,
) -> np.ndarray:
    out = _raw_trend_prediction(values, known, degree, max_samples, rng)
    out[known] = values[known]
    return out


def _boundary_gradient_candidate(values: np.ndarray, known: np.ndarray, damping: float = 0.025) -> np.ndarray:
    nearest = nearest_fill(values, known)
    smooth = gaussian_filter(nearest, sigma=1.6, mode="nearest")
    gy, gx = np.gradient(smooth.astype(np.float32))
    distance, indices = distance_transform_edt(~known, return_indices=True)
    iy, ix = indices[0], indices[1]
    y, x = np.indices(values.shape)
    dy = (y - iy).astype(np.float32)
    dx = (x - ix).astype(np.float32)
    linear = gx[iy, ix] * dx + gy[iy, ix] * dy
    attenuation = np.exp(-np.float32(damping) * distance.astype(np.float32))
    out = nearest + linear * attenuation
    gradients = np.sqrt(gx[known] ** 2 + gy[known] ** 2)
    q95 = float(np.percentile(gradients, 95)) if gradients.size else 0.0
    limit = np.float32(max(q95, 1.0e-6)) * np.maximum(distance.astype(np.float32), 1.0) * 2.8
    out = nearest + np.clip(out - nearest, -limit, limit)
    out[known] = values[known]
    return out.astype(np.float32)


def _rbf_candidate(
    values: np.ndarray, known: np.ndarray, max_anchors: int,
    rng: np.random.Generator, smoothing: float = 0.02,
) -> np.ndarray:
    ny, nx = values.shape
    yy, xx = np.indices(values.shape, dtype=np.float64)
    indices = _fit_sample_indices(known, max_anchors, rng)
    points = np.column_stack((xx.ravel()[indices] / max(nx - 1, 1), yy.ravel()[indices] / max(ny - 1, 1)))
    target = values.ravel()[indices].astype(np.float64)
    smooth_value = max(1.0e-8, smoothing * float(np.var(target)))
    neighbors = min(32, max(14, len(indices) // 20))
    model = RBFInterpolator(points, target, kernel="thin_plate_spline", smoothing=smooth_value, neighbors=neighbors)
    out = np.empty(values.size, dtype=np.float32)
    chunk = 120000
    flat_x = xx.ravel() / max(nx - 1, 1)
    flat_y = yy.ravel() / max(ny - 1, 1)
    for start in range(0, values.size, chunk):
        end = min(values.size, start + chunk)
        query = np.column_stack((flat_x[start:end], flat_y[start:end]))
        out[start:end] = model(query).astype(np.float32)
    result = out.reshape(values.shape)
    result[known] = values[known]
    return result


def _feature_signal(
    values: np.ndarray, known: np.ndarray, base: np.ndarray,
    features: list[np.ndarray], rng: np.random.Generator,
) -> tuple[float, list[int]]:
    if not features:
        return 0.0, []
    valid = known.copy()
    for feature in features:
        valid &= np.isfinite(feature)
    indices = _fit_sample_indices(valid, 16000, rng)
    if indices.size < 300:
        return 0.0, []
    trend = _raw_trend_prediction(values, known, 1, 30000, rng)
    residual = (values - trend).ravel()[indices].astype(np.float64)
    matrix = np.column_stack([f.ravel()[indices] for f in features]).astype(np.float64)
    scores = np.zeros(matrix.shape[1], dtype=np.float64)
    residual_std = float(np.std(residual))
    if residual_std <= 1.0e-9:
        return 0.0, []
    for j in range(matrix.shape[1]):
        col = matrix[:, j]
        col_std = float(np.std(col))
        if col_std <= 1.0e-9:
            continue
        corr = abs(float(np.mean((col-col.mean())*(residual-residual.mean())) / (col_std*residual_std)))
        if math.isfinite(corr):
            scores[j] = corr
    try:
        mi = mutual_info_regression(matrix, residual, random_state=17)
        if np.max(mi) > 0:
            scores += 0.08 * mi / np.max(mi)
    except Exception:
        pass
    order = np.argsort(scores)[::-1]
    selected = [int(i) for i in order if math.isfinite(float(scores[i])) and scores[i] > 0.03]
    top = float(scores[selected[0]]) if selected else 0.0
    return float(np.clip(top, 0.0, 1.0)), selected


def _feature_matrix(
    shape: tuple[int, int], features: list[np.ndarray], selected: list[int],
    bases: list[np.ndarray] | None = None,
) -> np.ndarray:
    ny, nx = shape
    yy, xx = np.indices(shape, dtype=np.float32)
    cols: list[np.ndarray] = [
        (xx / max(nx - 1, 1)).ravel(),
        (yy / max(ny - 1, 1)).ravel(),
    ]
    for idx in selected:
        feature = features[idx]
        finite = np.isfinite(feature)
        filled = nearest_fill(feature, finite)
        med = float(np.median(filled))
        scale = max(float(np.percentile(filled, 95) - np.percentile(filled, 5)), 1.0e-6)
        cols.append(((filled - med) / scale).ravel().astype(np.float32))
    for base in bases or []:
        med = float(np.median(base))
        scale = max(float(np.percentile(base, 95) - np.percentile(base, 5)), 1.0e-6)
        cols.append(((base - med) / scale).ravel().astype(np.float32))
    return np.column_stack(cols).astype(np.float32)


def _feature_linear_candidate(
    values: np.ndarray, known: np.ndarray, base: np.ndarray,
    features: list[np.ndarray], selected: list[int], neighbor_bases: list[np.ndarray],
    max_samples: int, rng: np.random.Generator, spectral: bool = False,
) -> np.ndarray:
    ny, nx = values.shape
    yy, xx = np.indices(values.shape, dtype=np.float32)
    xn = xx / max(nx - 1, 1)
    yn = yy / max(ny - 1, 1)
    cols: list[np.ndarray] = [np.ones(values.size, dtype=np.float32), xn.ravel(), yn.ravel()]
    if spectral:
        for frequency in (1.0, 2.0, 3.0, 4.0):
            for coord in (xn, yn, 0.5 * (xn + yn), 0.5 * (xn - yn + 1.0)):
                cols.append(np.sin(2.0 * np.pi * frequency * coord).ravel().astype(np.float32))
                cols.append(np.cos(2.0 * np.pi * frequency * coord).ravel().astype(np.float32))
    for idx in selected:
        feature = nearest_fill(features[idx], np.isfinite(features[idx]))
        med = float(np.median(feature))
        scale = max(float(np.percentile(feature, 95) - np.percentile(feature, 5)), 1.0e-6)
        cols.append(((feature - med) / scale).ravel().astype(np.float32))
    for neighbor in neighbor_bases[:2]:
        med = float(np.median(neighbor))
        scale = max(float(np.percentile(neighbor, 95) - np.percentile(neighbor, 5)), 1.0e-6)
        cols.append(((neighbor - med) / scale).ravel().astype(np.float32))
    matrix = np.column_stack(cols).astype(np.float64)
    indices = _fit_sample_indices(known, max_samples, rng)
    if indices.size < 500:
        return base.copy()
    target = values.ravel()[indices].astype(np.float64)
    center = float(np.median(target))
    scale = max(float(np.percentile(target, 95) - np.percentile(target, 5)), 1.0)
    alpha = 2.0e-3 if spectral else 2.0e-5
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(matrix[indices], (target - center) / scale)
    prediction = (center + scale * model.predict(matrix)).reshape(values.shape).astype(np.float32)
    prediction[known] = values[known]
    return prediction


def _feature_ridge_candidate(
    values: np.ndarray, known: np.ndarray, base: np.ndarray,
    features: list[np.ndarray], selected: list[int], neighbor_bases: list[np.ndarray],
    max_samples: int, rng: np.random.Generator,
) -> np.ndarray:
    if not selected and not neighbor_bases:
        return base.copy()
    matrix = _feature_matrix(values.shape, features, selected, neighbor_bases[:2])
    indices = _fit_sample_indices(known, max_samples, rng)
    if indices.size < 500:
        return base.copy()
    poly = PolynomialFeatures(degree=2, include_bias=True)
    train_x = poly.fit_transform(matrix[indices])
    target = values.ravel()[indices].astype(np.float64)
    center = float(np.median(target))
    scale = max(float(np.percentile(target, 95) - np.percentile(target, 5)), 1.0)
    model = Ridge(alpha=2.0e-3 * train_x.shape[1], fit_intercept=False)
    model.fit(train_x, (target - center) / scale)
    out = np.empty(values.size, dtype=np.float32)
    chunk = 120000
    for start in range(0, values.size, chunk):
        end = min(values.size, start + chunk)
        out[start:end] = (center + scale * model.predict(poly.transform(matrix[start:end]))).astype(np.float32)
    result = out.reshape(values.shape)
    result[known] = values[known]
    return result


def _feature_boost_candidate(
    values: np.ndarray, known: np.ndarray, base: np.ndarray,
    features: list[np.ndarray], selected: list[int], neighbor_bases: list[np.ndarray],
    max_samples: int, rng: np.random.Generator,
) -> np.ndarray:
    if not selected and not neighbor_bases:
        return base.copy()
    matrix = _feature_matrix(values.shape, features, selected, neighbor_bases[:2])
    valid = known & np.all(np.isfinite(matrix.reshape((*values.shape, matrix.shape[1]))), axis=2)
    indices = _fit_sample_indices(valid, max_samples, rng)
    if indices.size < 500:
        return base.copy()
    trend = _raw_trend_prediction(values, known, 2, max_samples, rng)
    target = (values - trend).ravel()[indices]


    model = ExtraTreesRegressor(
        n_estimators=40, max_depth=15, min_samples_leaf=24,
        max_features=min(0.82, max(0.48, 6 / max(matrix.shape[1], 1))),
        n_jobs=max(1, min(6, os.cpu_count() or 2)), random_state=37,
    )
    model.fit(matrix[indices], target)
    residual = np.empty(values.size, dtype=np.float32)
    chunk = 250000
    for start in range(0, values.size, chunk):
        end = min(values.size, start + chunk)
        residual[start:end] = model.predict(matrix[start:end]).astype(np.float32)
    residual_map = residual.reshape(values.shape)


    train_residual = target[np.isfinite(target)]
    residual_limit = max(float(np.percentile(np.abs(train_residual), 97.5)) * 1.35, 1.0)
    residual_map = np.clip(residual_map, -residual_limit, residual_limit)
    learned = trend + residual_map
    distance = distance_transform_edt(~known).astype(np.float32)
    known_distance = distance[~known]
    d80 = float(np.percentile(known_distance, 80)) if known_distance.size else 1.0
    d95 = float(np.percentile(known_distance, 95)) if known_distance.size else max(d80, 1.0)
    feature_weight = distance_levels(distance,d80,d95,(.62,.46,.30))
    out = (1.0 - feature_weight) * base + feature_weight * learned
    out[known] = values[known]
    return out.astype(np.float32)


def _extra_trees_candidate(
    values: np.ndarray, known: np.ndarray, base: np.ndarray,
    features: list[np.ndarray], selected: list[int], neighbor_bases: list[np.ndarray],
    max_samples: int, rng: np.random.Generator,
) -> np.ndarray:
    if not selected and not neighbor_bases:
        return base.copy()
    matrix = _feature_matrix(values.shape, features, selected, neighbor_bases[:2])
    indices = _fit_sample_indices(known, max_samples, rng)
    if indices.size < 500:
        return base.copy()
    trend = _raw_trend_prediction(values, known, 2, max_samples, rng)
    target = (values - trend).ravel()[indices]
    model = ExtraTreesRegressor(
        n_estimators=96, max_depth=22, min_samples_leaf=12,
        max_features=min(0.85, max(0.45, 6 / max(matrix.shape[1], 1))),
        n_jobs=max(1, min(6, os.cpu_count() or 2)), random_state=43,
    )
    model.fit(matrix[indices], target)
    residual = np.empty(values.size, dtype=np.float32)
    chunk = 220000
    for start in range(0, values.size, chunk):
        end = min(values.size, start + chunk)
        residual[start:end] = model.predict(matrix[start:end]).astype(np.float32)
    residual_map = residual.reshape(values.shape)
    train_residual = target[np.isfinite(target)]
    residual_limit = max(float(np.percentile(np.abs(train_residual), 97.5)) * 1.25, 1.0)
    residual_map = np.clip(residual_map, -residual_limit, residual_limit)
    learned = trend + residual_map
    distance = distance_transform_edt(~known).astype(np.float32)
    unknown_distance = distance[~known]
    d70 = float(np.percentile(unknown_distance, 70)) if unknown_distance.size else 1.0
    d90 = float(np.percentile(unknown_distance, 90)) if unknown_distance.size else max(d70, 1.0)
    feature_weight = distance_levels(distance,d70,d90,(.60,.42,.25))
    out = (1.0 - feature_weight) * base + feature_weight * learned
    out[known] = values[known]
    return out.astype(np.float32)


def _neighbor_thickness_candidates(
    target_index: int, surfaces: list[np.ndarray], masks: list[np.ndarray],
    base_arrays: list[np.ndarray], rng: np.random.Generator,
) -> list[tuple[str, np.ndarray]]:
    result: list[tuple[str, np.ndarray]] = []
    target_values = surfaces[target_index]
    target_known = masks[target_index]
    for neighbor_index in (target_index - 1, target_index + 1):
        if not 0 <= neighbor_index < len(surfaces):
            continue
        overlap = target_known & masks[neighbor_index]
        if np.count_nonzero(overlap) < max(300, int(0.005 * target_values.size)):
            continue
        thickness = np.full_like(target_values, np.nan, dtype=np.float32)
        thickness[overlap] = target_values[overlap] - surfaces[neighbor_index][overlap]
        harmonic = _harmonic_fill(thickness, overlap, iterations=170, tolerance=2.0e-3)
        trend = _trend_candidate(thickness, overlap, degree=2, max_samples=40000, rng=rng)
        candidate = base_arrays[neighbor_index] + 0.65 * harmonic + 0.35 * trend
        candidate[target_known] = target_values[target_known]
        result.append((f"thickness_{neighbor_index}", candidate.astype(np.float32)))
    return result


def _low_rank_candidate(
    target_index: int, surfaces: list[np.ndarray], masks: list[np.ndarray],
    base_arrays: list[np.ndarray], iterations: int = 8,
) -> np.ndarray:
    if len(surfaces) < 3:
        return base_arrays[target_index].copy()
    normalized: list[np.ndarray] = []
    medians: list[float] = []
    scales: list[float] = []
    for values, mask, base in zip(surfaces, masks, base_arrays):
        med = float(np.nanmedian(values[mask]))
        scale = _robust_scale(values, mask)
        medians.append(med)
        scales.append(scale)
        normalized.append(((base - med) / scale).astype(np.float32))
    matrix = np.stack([a.ravel() for a in normalized], axis=0).astype(np.float64)
    rank = max(1, min(3, len(surfaces) - 1))
    for _ in range(min(iterations, 4)):
        row_mean = matrix.mean(axis=1, keepdims=True)
        centered = matrix - row_mean
        covariance = centered @ centered.T / max(centered.shape[1], 1)
        eigvals, eigvecs = np.linalg.eigh(covariance)
        basis = eigvecs[:, np.argsort(eigvals)[::-1][:rank]]
        reconstructed = basis @ (basis.T @ centered) + row_mean
        for i, (values, mask) in enumerate(zip(surfaces, masks)):
            known_flat = mask.ravel()
            matrix[i, ~known_flat] = reconstructed[i, ~known_flat]
            matrix[i, known_flat] = ((values.ravel()[known_flat] - medians[i]) / scales[i])
    out = (matrix[target_index].reshape(surfaces[target_index].shape) * scales[target_index] + medians[target_index]).astype(np.float32)
    out[masks[target_index]] = surfaces[target_index][masks[target_index]]
    return out


def _gpu_status() -> tuple[bool, str]:
    try:
        import torch
        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
        return False, "CPU"
    except Exception:
        return False, "PyTorch не установлен"


def _neural_residual_candidate(
    values: np.ndarray, known: np.ndarray, base: np.ndarray,
    features: list[np.ndarray], selected: list[int], neighbor_bases: list[np.ndarray],
    max_samples: int, rng: np.random.Generator, use_gpu: bool,
) -> np.ndarray:
    try:
        import torch
        from torch import nn
    except Exception:
        return base.copy()
    if use_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
    elif os.environ.get("GEOSURFACE_ALLOW_CPU_NEURAL") == "1":
        device = torch.device("cpu")
    else:
        return base.copy()
    raw = _feature_matrix(values.shape, features, selected, neighbor_bases[:2])
    x = raw[:, 0:1]
    y = raw[:, 1:2]
    fourier = [raw]
    for frequency in (1.0, 2.0, 4.0, 8.0, 16.0):
        fourier.extend([
            np.sin(2.0 * np.pi * frequency * x), np.cos(2.0 * np.pi * frequency * x),
            np.sin(2.0 * np.pi * frequency * y), np.cos(2.0 * np.pi * frequency * y),
        ])
    matrix = np.concatenate(fourier, axis=1).astype(np.float32)
    indices = _fit_sample_indices(known, min(max_samples, 75000), rng)
    if indices.size < 1000:
        return base.copy()
    scale = _robust_scale(values, known)
    target = ((values - base) / scale).ravel()[indices].astype(np.float32)
    train_x = torch.from_numpy(matrix[indices]).to(device)
    train_y = torch.from_numpy(target[:, None]).to(device)
    torch.manual_seed(71)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(71)
    model = nn.Sequential(
        nn.Linear(matrix.shape[1], 128), nn.SiLU(),
        nn.Linear(128, 128), nn.SiLU(),
        nn.Linear(128, 64), nn.SiLU(),
        nn.Linear(64, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2.0e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.35)
    batch = min(4096, indices.size)
    generator = torch.Generator(device=device)
    generator.manual_seed(79)
    model.train()
    steps = 300 if device.type == "cuda" else 90
    for step in range(steps):
        choice = torch.randint(0, indices.size, (batch,), generator=generator, device=device)
        pred = model(train_x[choice])
        loss = loss_fn(pred, train_y[choice])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    model.eval()
    residual = np.empty(values.size, dtype=np.float32)
    chunk = 180000 if device.type == "cuda" else 45000
    with torch.no_grad():
        for start in range(0, values.size, chunk):
            end = min(values.size, start + chunk)
            tensor = torch.from_numpy(matrix[start:end]).to(device)
            residual[start:end] = model(tensor).squeeze(1).detach().cpu().numpy().astype(np.float32) * scale
    distance = distance_transform_edt(~known).astype(np.float32)
    attenuation = 1.0 / (1.0 + 0.008 * distance)
    out = base + residual.reshape(values.shape) * attenuation
    out[known] = values[known]
    return out.astype(np.float32)


def _sector_map(shape: tuple[int, int], reference_mask: np.ndarray) -> np.ndarray:
    y, x = np.indices(shape, dtype=np.float32)
    points = np.argwhere(reference_mask)
    if points.size:
        cy, cx = points.mean(axis=0)
    else:
        cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    angle = np.arctan2(y - cy, x - cx)

    return (((angle + np.pi / 4.0) % (2.0 * np.pi)) // (np.pi / 2.0)).astype(np.int8)


def _valid_fold(hidden: np.ndarray, known: np.ndarray) -> bool:
    n_hidden = int(np.count_nonzero(hidden))
    n_train = int(np.count_nonzero(known & ~hidden))
    return n_hidden >= max(160, int(0.002 * known.size)) and n_train >= max(500, int(0.22 * np.count_nonzero(known)))


def _make_folds(known: np.ndarray, predictor_arrays: list[np.ndarray] | None = None) -> tuple[list[Fold], dict[str, Any]]:
    unknown = ~known
    if not unknown.any():
        return [], {"missing": False, "distance_quantiles": [0.0, 0.0, 0.0], "sector_fractions": [0, 0, 0, 0]}
    target_distance = distance_transform_edt(unknown)
    distance_values = target_distance[unknown]
    q50, q80, q95 = [float(v) for v in np.percentile(distance_values, [50, 80, 95])]
    max_width = max(3, int(0.60 * min(known.shape)))
    widths = sorted({max(2, min(max_width, int(round(v)))) for v in (q50, q80, q95)})
    inside_distance = distance_transform_edt(known)
    sectors = _sector_map(known.shape, known)
    sector_counts = np.bincount(sectors[unknown].ravel(), minlength=4).astype(np.float64)
    sector_fraction = sector_counts / max(float(sector_counts.sum()), 1.0)
    folds: list[Fold] = []

    for index, width in enumerate(widths):
        current = width
        while current >= 2:
            hidden = known & (inside_distance <= current)
            if _valid_fold(hidden, known):
                folds.append(Fold(
                    name=f"depth_{current}", kind="depth_matched", hidden=hidden,
                    train=known & ~hidden, sector=-1,
                    weight=0.45 + 0.25 * index, representative_depth=float(current),
                ))
                break
            current = int(current * 0.78)

    directional_width = max(2, min(max_width, int(round(q80))))
    for sector in range(4):
        if sector_fraction[sector] < 0.08:
            continue
        current = directional_width
        while current >= 2:
            hidden = known & (inside_distance <= current) & (sectors == sector)

            hidden = binary_dilation(hidden, iterations=max(1, current // 10)) & known & (inside_distance <= current * 1.15)
            if _valid_fold(hidden, known):
                folds.append(Fold(
                    name=f"sector_{sector+1}_depth_{current}", kind="directional_depth",
                    hidden=hidden, train=known & ~hidden, sector=sector,
                    weight=0.8 + 1.6 * float(sector_fraction[sector]), representative_depth=float(current),
                ))
                break
            current = int(current * 0.78)


    coords = np.argwhere(known)
    if coords.size:
        cy, cx = np.median(coords, axis=0).astype(int)
        half = max(3, min(max_width // 2, int(round(q50))))
        y0, y1 = max(0, cy - half), min(known.shape[0], cy + half)
        x0, x1 = max(0, cx - half), min(known.shape[1], cx + half)
        block = np.zeros_like(known)
        block[y0:y1, x0:x1] = True
        hidden = block & known
        if _valid_fold(hidden, known):
            folds.append(Fold("internal_block", "contiguous_block", hidden, known & ~hidden, -1, 0.35, float(half)))


    predictor_arrays = predictor_arrays or []
    yy, xx = np.indices(known.shape, dtype=np.float32)
    candidate_predictors = [xx / max(known.shape[1] - 1, 1), yy / max(known.shape[0] - 1, 1)] + list(predictor_arrays)
    scored: list[tuple[float, np.ndarray, float]] = []
    for predictor in candidate_predictors:
        finite = np.isfinite(predictor)
        train_values = predictor[known & finite]
        predictor_target_values = predictor[unknown & finite]
        if train_values.size < 200 or predictor_target_values.size < 80:
            continue
        q10, q90 = np.percentile(train_values, [10, 90])
        scale = max(float(q90 - q10), 1.0e-6)
        shift = float((np.median(predictor_target_values) - np.median(train_values)) / scale)
        if abs(shift) >= 0.12:
            normalized = (predictor - float(np.median(train_values))) / scale
            scored.append((abs(shift), normalized.astype(np.float32), 1.0 if shift >= 0 else -1.0))
    if scored:
        scored.sort(key=lambda row: row[0], reverse=True)
        projection = np.zeros(known.shape, dtype=np.float32)
        weight_sum = 0.0
        for score, predictor, direction in scored[:4]:
            weight = min(score, 3.0)
            projection += np.float32(weight * direction) * predictor
            weight_sum += weight
        projection /= max(weight_sum, 1.0e-6)
        known_projection = projection[known & np.isfinite(projection)]
        target_fraction = float(np.mean(unknown))
        hide_fraction = min(0.40, max(0.18, target_fraction * 0.75))
        threshold = float(np.quantile(known_projection, 1.0 - hide_fraction))
        hidden = known & np.isfinite(projection) & (projection >= threshold)

        labels, count = label(hidden)
        if count > 1:
            sizes = np.bincount(labels.ravel())
            keep = int(np.argmax(sizes[1:]) + 1) if sizes.size > 1 else 0
            component = labels == keep
            if np.count_nonzero(component) >= 0.55 * np.count_nonzero(hidden):
                hidden = component
        if _valid_fold(hidden, known):
            folds.append(Fold(
                "predictor_shift", "feature_shift", hidden, known & ~hidden, -1, 1.25,
                q80,
            ))


    unique: list[Fold] = []
    signatures: list[np.ndarray] = []
    for fold in folds:
        duplicate = False
        for other in signatures:
            union = np.count_nonzero(fold.hidden | other)
            overlap = np.count_nonzero(fold.hidden & other)
            if union and overlap / union > 0.92:
                duplicate = True
                break
        if not duplicate:
            unique.append(fold)
            signatures.append(fold.hidden)
    return unique[:6], {
        "missing": True,
        "distance_quantiles": [q50, q80, q95],
        "max_distance": float(np.max(distance_values)),
        "sector_fractions": [float(v) for v in sector_fraction],
        "predictor_shift_fold": bool(any(f.kind == "feature_shift" for f in unique[:6])),
    }


def _estimate_orientation(values: np.ndarray, known: np.ndarray) -> float:
    filled = gaussian_filter(nearest_fill(values, known), sigma=2.0)
    gy, gx = np.gradient(filled.astype(np.float64))
    sample = known & np.isfinite(gx) & np.isfinite(gy)
    if np.count_nonzero(sample) < 50:
        return 0.0
    vectors = np.column_stack((gx[sample], gy[sample]))
    covariance = np.cov(vectors, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(covariance)
    normal = eigvecs[:, int(np.argmax(eigvals))]
    normal_angle = math.degrees(math.atan2(normal[1], normal[0]))
    return float((normal_angle + 90.0) % 180.0)


def _candidate_bank(
    target_index: int,
    surface_values: list[np.ndarray], surface_masks: list[np.ndarray],
    static_bases: list[np.ndarray], feature_arrays: list[np.ndarray],
    train_mask: np.ndarray, settings: Settings, rng: np.random.Generator,
    heavy_families: set[str] | None = None,
    polynomial_degrees: list[int] | None = None,
    anisotropy_ratios: list[float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:


    source_values = surface_values[target_index]
    values = source_values.copy()
    values[~train_mask] = np.nan
    direct = _harmonic_fill(values, train_mask, iterations=145, tolerance=2.5e-3)
    bases = [direct]
    angle = _estimate_orientation(values, train_mask)
    ratios = anisotropy_ratios or [0.62, 0.80]
    degrees = polynomial_degrees or [1, 2]
    candidates: dict[str, np.ndarray] = {"harmonic": direct}


    mandatory_degrees = list(dict.fromkeys([1, 2, 3] + list(degrees)))[:3]
    for degree in mandatory_degrees:
        candidates[f"trend_{degree}"] = _trend_candidate(
            values, train_mask, degree=degree,
            max_samples=min(settings.max_training_samples, 60000), rng=rng,
        )
    candidates["boundary_gradient"] = _boundary_gradient_candidate(values, train_mask)
    signal, selected_features = _feature_signal(values, train_mask, direct, feature_arrays, rng)
    heavy_families = heavy_families or set()
    neighbors: list[np.ndarray] = []
    selected_features = selected_features[: settings.max_features]


    if selected_features:
        candidates["feature_linear"] = _feature_linear_candidate(
            values, train_mask, direct, feature_arrays, selected_features,
            [], settings.max_training_samples, rng, spectral=False,
        )
        candidates["feature_spectral"] = _feature_linear_candidate(
            values, train_mask, direct, feature_arrays, selected_features,
            [], settings.max_training_samples, rng, spectral=True,
        )


        candidates["feature_boost"] = _feature_boost_candidate(
            values, train_mask, direct, feature_arrays, selected_features,
            [], settings.max_training_samples, rng,
        )
    if "extra_anisotropy" in heavy_families:
        for ratio in ratios[:2]:
            for delta, suffix in ((-35.0, "minus35"), (35.0, "plus35"), (90.0, "cross")):
                name = f"anisotropic_{ratio:.2f}_{suffix}"
                candidates[name] = _harmonic_fill(
                    values, train_mask, iterations=155, angle_deg=(angle + delta) % 180,
                    anisotropy_ratio=float(ratio), tolerance=1.8e-3,
                )
        for degree in degrees:
            name = f"trend_{degree}"
            if name not in candidates:
                candidates[name] = _trend_candidate(values, train_mask, degree, 65000, rng)
    if "rbf" in heavy_families:
        try:
            candidates["rbf"] = _rbf_candidate(values, train_mask, max_anchors=480, rng=rng)
        except Exception:
            pass
    if "feature_boost" in heavy_families and selected_features:


        pass
    gpu_available, gpu_name = _gpu_status()
    if (
        "neural_residual" in heavy_families and settings.enable_neural_candidate and
        (gpu_available or os.environ.get("GEOSURFACE_ALLOW_CPU_NEURAL") == "1")
    ):
        candidates["neural_residual"] = _neural_residual_candidate(
            values, train_mask, direct, feature_arrays, selected_features,
            neighbors, settings.max_training_samples, rng,
            use_gpu=settings.use_gpu_automatically,
        )
    for array in candidates.values():
        array[train_mask] = values[train_mask]
    return candidates, {
        "orientation_deg": angle,
        "feature_signal": signal,
        "selected_feature_indices": selected_features,
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
    }


@dataclass
class ValidationBundle:
    truth: np.ndarray
    distances: np.ndarray
    sectors: np.ndarray
    fold_ids: np.ndarray
    fold_weights: np.ndarray
    candidate_predictions: dict[str, np.ndarray]
    validations: dict[str, CandidateValidation]
    folds: list[Fold]
    target_profile: dict[str, Any]
    diagnostics: dict[str, Any]
    angular_weights: np.ndarray | None = None


def _metric_row(metrics: Metrics) -> dict[str, Any]:
    return asdict(metrics)


def _candidate_rank(validation: CandidateValidation) -> float:
    if not validation.fold_metrics:
        return validation.metrics.score
    weighted = 0.0
    total = 0.0
    worst = 0.0
    for row in validation.fold_metrics:
        weight = float(row.get("weight", 1.0))
        score = float(row["metrics"]["score"])
        weighted += weight * score
        total += weight
        if row.get("kind") != "contiguous_block":
            worst = max(worst, score)
    return 0.68 * weighted / max(total, 1.0e-9) + 0.32 * worst


def _evaluate_surface(
    target_index: int,
    surface_values: list[np.ndarray], surface_masks: list[np.ndarray],
    static_bases: list[np.ndarray], feature_arrays: list[np.ndarray],
    folds: list[Fold], target_profile: dict[str, Any], settings: Settings,
    rng: np.random.Generator, heavy_plan: dict[str, Any] | None,
    log: LogCallback | None = None, cancel_flag: Callable[[], bool] | None = None,
) -> ValidationBundle:
    if not folds:
        raise ValueError("Невозможно построить пространственные контрольные области")
    heavy_families = set(heavy_plan.get("heavy_families", [])) if heavy_plan else set()
    degrees = list(heavy_plan.get("polynomial_degrees", [1, 2])) if heavy_plan else [1, 2]
    ratios = list(heavy_plan.get("anisotropy_ratios", [0.62, 0.80])) if heavy_plan else [0.62, 0.80]
    truth_chunks: list[np.ndarray] = []
    distance_chunks: list[np.ndarray] = []
    sector_chunks: list[np.ndarray] = []
    angular_chunks: list[np.ndarray] = []
    fold_id_chunks: list[np.ndarray] = []
    fold_weight_chunks: list[np.ndarray] = []
    prediction_chunks: dict[str, list[np.ndarray]] = {}
    fold_candidate_metrics: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    sector_grid = _sector_map(surface_values[target_index].shape, surface_masks[target_index])
    angular_grid = sector_weights(surface_masks[target_index])
    heavy_fold_ids: set[int] = set()
    if heavy_families:
        depth_ids = [i for i, f in enumerate(folds) if f.kind == "depth_matched"]
        if depth_ids:
            heavy_fold_ids.add(max(depth_ids, key=lambda i: folds[i].representative_depth))
        directional_ids = [i for i, f in enumerate(folds) if f.kind == "directional_depth"]
        if directional_ids:
            heavy_fold_ids.add(max(directional_ids, key=lambda i: folds[i].weight))
        if not heavy_fold_ids:
            heavy_fold_ids.add(0)

    for fold_id, fold in enumerate(folds):
        _check_cancel(cancel_flag)


        active_heavy = {name for name in heavy_families if name in {"rbf", "feature_boost"}}
        if fold_id in heavy_fold_ids:
            active_heavy |= set(heavy_families)
        if fold.kind == "contiguous_block":
            active_heavy.discard("rbf")
            active_heavy.discard("extra_anisotropy")
            active_heavy.discard("neural_residual")
        candidates, meta = _candidate_bank(
            target_index, surface_values, surface_masks, static_bases, feature_arrays,
            fold.train, settings, rng, active_heavy, degrees, ratios,
        )
        metas.append(meta)
        truth = surface_values[target_index][fold.hidden].astype(np.float32)
        distance = distance_transform_edt(~fold.train)[fold.hidden].astype(np.float32)
        sectors = sector_grid[fold.hidden].astype(np.int8)
        truth_chunks.append(truth)
        distance_chunks.append(distance)
        sector_chunks.append(sectors)
        angular_chunks.append(angular_grid[:, fold.hidden])
        fold_id_chunks.append(np.full(truth.size, fold_id, dtype=np.int16))
        fold_weight_chunks.append(np.full(truth.size, fold.weight, dtype=np.float32))
        fallback = candidates["harmonic"][fold.hidden].astype(np.float32)
        if "harmonic" not in prediction_chunks:
            prediction_chunks["harmonic"] = []
        prior_harmonic = [chunk.copy() for chunk in prediction_chunks["harmonic"]]
        prediction_chunks["harmonic"].append(fallback)
        for name in candidates:
            if name == "harmonic":
                continue
            if name not in prediction_chunks:
                prediction_chunks[name] = [chunk.copy() for chunk in prior_harmonic]
            prediction_chunks[name].append(candidates[name][fold.hidden].astype(np.float32))
        for name in list(prediction_chunks):
            if name != "harmonic" and len(prediction_chunks[name]) == fold_id:
                prediction_chunks[name].append(fallback.copy())
        fold_candidate_metrics.append({
            "fold": fold.name, "kind": fold.kind, "weight": fold.weight,
            "candidate_metrics": {
                name: _metric_row(_metrics(truth, array[fold.hidden], _robust_scale(surface_values[target_index], fold.hidden)))
                for name, array in candidates.items()
            },
        })
        _log(f"  {fold.name}: проверено {len(candidates)} методов", log)


    for name, chunks in prediction_chunks.items():
        while len(chunks) < len(folds):
            chunks.append(prediction_chunks["harmonic"][len(chunks)].copy())
    truth_all = np.concatenate(truth_chunks)
    distance_all = np.concatenate(distance_chunks)
    sector_all = np.concatenate(sector_chunks)
    fold_ids = np.concatenate(fold_id_chunks)
    fold_weights = np.concatenate(fold_weight_chunks)
    candidate_predictions = {name: np.concatenate(chunks) for name, chunks in prediction_chunks.items()}
    scale = _robust_scale(surface_values[target_index], surface_masks[target_index])
    q50, q80, q95 = target_profile.get("distance_quantiles", [0.0, 0.0, 0.0])
    distance_ranges = {
        "near": (0.0, max(1.0, float(q50))),
        "middle": (max(1.0, float(q50)), max(float(q80), float(q50) + 1.0)),
        "far": (max(float(q80), float(q50) + 1.0), float("inf")),
    }
    validations: dict[str, CandidateValidation] = {}
    for name, prediction in candidate_predictions.items():
        overall = _metrics(truth_all, prediction, scale)
        fold_rows: list[dict[str, Any]] = []
        for fold_id, fold in enumerate(folds):
            select = fold_ids == fold_id
            row_metrics = _metrics(truth_all[select], prediction[select], scale)
            fold_rows.append({
                "fold": fold.name, "kind": fold.kind, "weight": fold.weight,
                "representative_depth": fold.representative_depth,
                "metrics": _metric_row(row_metrics),
            })
        distance_metrics: dict[str, dict[str, float]] = {}
        for label_name, (low, high) in distance_ranges.items():
            select = (distance_all > low) & (distance_all <= high)
            if np.count_nonzero(select) >= 80:
                distance_metrics[label_name] = _metric_row(_metrics(truth_all[select], prediction[select], scale))
        sector_metrics: dict[str, dict[str, float]] = {}
        for sector in range(4):
            select = sector_all == sector
            if np.count_nonzero(select) >= 80:
                sector_metrics[str(sector)] = _metric_row(_metrics(truth_all[select], prediction[select], scale))
        validations[name] = CandidateValidation(name, overall, fold_rows, distance_metrics, sector_metrics)
    diagnostics = {
        "feature_signal": float(np.mean([m.get("feature_signal", 0.0) for m in metas])) if metas else 0.0,
        "orientation_deg": float(np.median([m.get("orientation_deg", 0.0) for m in metas])) if metas else 0.0,
        "gpu_available": bool(any(m.get("gpu_available", False) for m in metas)),
        "gpu_name": next((str(m.get("gpu_name")) for m in metas if m.get("gpu_name")), "CPU"),
        "candidate_count": len(validations),
    }
    return ValidationBundle(
        truth_all, distance_all, sector_all, fold_ids, fold_weights,
        candidate_predictions, validations, folds, target_profile, diagnostics,
        np.concatenate(angular_chunks, axis=1),
    )


def _best_blend_for_subset(
    bundle: ValidationBundle, select: np.ndarray, candidate_names: list[str], scale: float,
) -> tuple[list[str], list[float], Metrics]:
    if np.count_nonzero(select) < 80:
        name = candidate_names[0]
        return [name], [1.0], _metrics(bundle.truth[select], bundle.candidate_predictions[name][select], scale)
    ranked = sorted(candidate_names, key=lambda n: _candidate_rank(bundle.validations[n]))
    best_rank = _candidate_rank(bundle.validations[ranked[0]])
    rank_limit = max(0.78, best_rank * 2.55)
    top = [name for name in ranked if _candidate_rank(bundle.validations[name]) <= rank_limit][:10]
    if not top:
        top = ranked[:1]
    best_name = min(top, key=lambda n: _metrics(bundle.truth[select], bundle.candidate_predictions[n][select], scale).score)
    best_names = [best_name]
    best_weights = [1.0]
    best_metrics = _metrics(bundle.truth[select], bundle.candidate_predictions[best_name][select], scale)


    for first_index, first in enumerate(top):
        for second in top[first_index + 1:]:
            for alpha in (0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85):
                pred = (1.0 - alpha) * bundle.candidate_predictions[first][select] + alpha * bundle.candidate_predictions[second][select]
                metrics = _metrics(bundle.truth[select], pred, scale)
                improves = metrics.score < best_metrics.score * 0.992
                tail_ok = metrics.normalized_p95 <= best_metrics.normalized_p95 * 1.025
                if improves and tail_ok:
                    best_names = [first, second]
                    best_weights = [1.0 - alpha, alpha]
                    best_metrics = metrics
    return best_names, best_weights, best_metrics


def _apply_plan_to_validation(bundle: ValidationBundle, plan: SelectionPlan) -> np.ndarray:
    q50, q80, _ = bundle.target_profile.get("distance_quantiles", [0., 0., 0.])
    weights = distance_weights(bundle.distances, q50, q80)
    def mixture(row):
        row = row or {"candidates": plan.default_candidates, "weights": plan.default_weights}
        out = np.zeros_like(bundle.truth, dtype=np.float32)
        total = 0.
        for name, weight in zip(row["candidates"], row["weights"]):
            if name in bundle.candidate_predictions and weight > 0:
                out += np.float32(weight) * bundle.candidate_predictions[name]
                total += weight
        return out / max(total, 1e-6)
    base = sum(weights[k] * mixture(plan.distance_plans.get(k)) for k in weights)
    # Older serialized bundles may not contain angles; report their legacy
    # sector scope instead of fabricating angular locations.
    if bundle.angular_weights is None:
        return base.astype(np.float32)
    added = np.zeros_like(base); alpha_sum = np.zeros_like(base)
    for j, row in plan.sector_plans.items():
        alpha = np.float32(np.clip(row.get("strength", .58), 0., .9)) * bundle.angular_weights[int(j)]
        added += alpha * mixture(row); alpha_sum += alpha
    return ((1-alpha_sum)*base+added).astype(np.float32)


def _plan_worst_normalized_p80(bundle: ValidationBundle, plan: SelectionPlan, scale: float) -> tuple[float, float]:
    prediction = _apply_plan_to_validation(bundle, plan)
    sector_values: list[float] = []
    for sector in range(4):
        select = bundle.sectors == sector
        if np.count_nonzero(select) >= 80:
            sector_values.append(_metrics(bundle.truth[select], prediction[select], scale).normalized_p80)
    fold_values: list[float] = []
    for fold_id, fold in enumerate(bundle.folds):
        select = bundle.fold_ids == fold_id
        if np.count_nonzero(select) >= 80 and fold.kind != "contiguous_block":
            fold_values.append(_metrics(bundle.truth[select], prediction[select], scale).normalized_p80)
    return max(sector_values, default=plan.estimated_metrics.normalized_p80), max(fold_values, default=plan.estimated_metrics.normalized_p80)


def _is_transform_candidate(name: str) -> bool:
    low = name.lower()
    return low.startswith("feature_") or "neural" in low


def _subset_candidate_metrics(
    bundle: ValidationBundle, select: np.ndarray, names: list[str], scale: float,
) -> tuple[str | None, Metrics | None]:
    eligible = [n for n in names if n in bundle.candidate_predictions]
    if not eligible or np.count_nonzero(select) < 80:
        return None, None
    best = min(eligible, key=lambda n: _metrics(bundle.truth[select], bundle.candidate_predictions[n][select], scale).score)
    return best, _metrics(bundle.truth[select], bundle.candidate_predictions[best][select], scale)


def _select_plan(bundle: ValidationBundle, scale: float) -> SelectionPlan:
    names = list(bundle.validations)
    ranked = sorted(names, key=lambda name: _candidate_rank(bundle.validations[name]))
    spatial_ranked = [n for n in ranked if not _is_transform_candidate(n)]
    transform_ranked = [n for n in ranked if _is_transform_candidate(n)]
    all_select = np.ones(bundle.truth.size, dtype=bool)
    _spatial_name, spatial_metrics = _subset_candidate_metrics(bundle, all_select, spatial_ranked, scale)
    _transform_name, transform_metrics = _subset_candidate_metrics(bundle, all_select, transform_ranked, scale)
    global_transform_gain = -1.0
    if spatial_metrics is not None and transform_metrics is not None:
        global_transform_gain = (spatial_metrics.normalized_p80 - transform_metrics.normalized_p80) / max(spatial_metrics.normalized_p80, 1.0e-9)


    default_pool = ranked[:14] if global_transform_gain >= 0.03 else spatial_ranked[:12]
    if not default_pool:
        default_pool = ranked[:1]
    default_names, default_weights, _ = _best_blend_for_subset(bundle, all_select, default_pool, scale)
    global_prediction = np.zeros_like(bundle.truth, dtype=np.float32)
    for name, weight in zip(default_names, default_weights):
        global_prediction += np.float32(weight) * bundle.candidate_predictions[name]

    q50, q80, _q95 = bundle.target_profile.get("distance_quantiles", [0.0, 0.0, 0.0])
    distance_masks = {
        "near": bundle.distances <= max(1.0, q50),
        "middle": (bundle.distances > max(1.0, q50)) & (bundle.distances <= max(q80, q50 + 1.0)),
        "far": bundle.distances > max(q80, q50 + 1.0),
    }
    distance_plans: dict[str, dict[str, Any]] = {}
    zone_thresholds = {"near": 0.025, "middle": 0.045, "far": 0.06}
    for label_name, select in distance_masks.items():
        if np.count_nonzero(select) < 160:
            continue
        baseline = _metrics(bundle.truth[select], global_prediction[select], scale)
        _local_spatial_name, local_spatial = _subset_candidate_metrics(bundle, select, spatial_ranked, scale)
        _local_transform_name, local_transform = _subset_candidate_metrics(bundle, select, transform_ranked, scale)
        local_field_gain = -1.0
        if local_spatial is not None and local_transform is not None:
            local_field_gain = (local_spatial.normalized_p80 - local_transform.normalized_p80) / max(local_spatial.normalized_p80, 1.0e-9)
        allow_transforms = local_field_gain >= zone_thresholds[label_name]
        if label_name == "far" and global_transform_gain < 0.0:
            allow_transforms = False
        if allow_transforms:
            eligible = ranked[:14]
        else:
            eligible = spatial_ranked[:12]
        if label_name == "far":
            stable = {"harmonic", "boundary_gradient"}
            eligible = [n for n in eligible if (n.startswith("trend_") or n in stable or n in default_names or n in {"feature_linear", "feature_boost", "neural_residual"})]
        if not eligible:
            eligible = list(default_names)
        selected, weights, metrics = _best_blend_for_subset(bundle, select, eligible, scale)
        gain = (baseline.normalized_p80 - metrics.normalized_p80) / max(baseline.normalized_p80, 1e-9)
        tail_ok = metrics.normalized_p95 <= baseline.normalized_p95 * (1.01 if label_name == "far" else 1.03)
        bias_ok = abs(metrics.bias) <= max(abs(baseline.bias) * 1.12, 0.03 * scale)
        accept = gain >= zone_thresholds[label_name] and tail_ok and bias_ok
        if not accept:
            selected, weights, metrics = list(default_names), list(default_weights), baseline
        distance_plans[label_name] = {
            "candidates": selected, "weights": weights,
            "validation": _metric_row(metrics),
            "gain_vs_global_percent": float(max(0.0, gain) * 100.0) if accept else 0.0,
            "transform_gate": {
                "global_gain_percent": float(global_transform_gain * 100.0),
                "zone_gain_percent": float(local_field_gain * 100.0),
                "allowed": bool(allow_transforms),
            },
        }

    provisional = SelectionPlan(
        list(default_names), list(default_weights), distance_plans, {},
        _metrics(bundle.truth, global_prediction, scale), list(default_names),
    )
    sector_plans: dict[str, dict[str, Any]] = {}
    plan_prediction = _apply_plan_to_validation(bundle, provisional)
    for sector in range(4):
        select = bundle.sectors == sector
        if np.count_nonzero(select) < 450 or len(ranked) < 2:
            continue
        base_metrics = _metrics(bundle.truth[select], plan_prediction[select], scale)
        _sname, sm = _subset_candidate_metrics(bundle, select, spatial_ranked, scale)
        _tname, tm = _subset_candidate_metrics(bundle, select, transform_ranked, scale)
        sector_field_gain = -1.0
        if sm is not None and tm is not None:
            sector_field_gain = (sm.normalized_p80 - tm.normalized_p80) / max(sm.normalized_p80, 1.0e-9)
        pool = ranked[:12] if sector_field_gain >= 0.05 else spatial_ranked[:10]
        if not pool:
            continue
        selected, weights, metrics = _best_blend_for_subset(bundle, select, pool, scale)
        if (
            metrics.normalized_p80 < base_metrics.normalized_p80 * 0.90 and
            metrics.normalized_p95 <= base_metrics.normalized_p95 * 1.002 and
            abs(metrics.bias) <= max(abs(base_metrics.bias) * 1.08, 0.025 * scale)
        ):
            sector_plans[str(sector)] = {
                "candidates": selected, "weights": weights, "strength": 0.28,
                "validation": _metric_row(metrics),
                "transform_gain_percent": float(sector_field_gain * 100.0),
            }
    provisional.sector_plans = sector_plans
    final_prediction = _apply_plan_to_validation(bundle, provisional)
    provisional.estimated_metrics = _metrics(bundle.truth, final_prediction, scale)
    provisional.selected_candidates = list(dict.fromkeys(
        list(default_names) +
        [name for row in distance_plans.values() for name in row["candidates"]] +
        [name for row in sector_plans.values() for name in row["candidates"]]
    ))
    return provisional


def _blend_full_candidates(
    candidates: dict[str, np.ndarray], plan: SelectionPlan,
    known: np.ndarray, target_profile: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Spatially smooth mixture of validated candidates.

    Older builds switched candidate mixtures with hard masks at distance-zone and
    sector boundaries. That is mathematically valid but can make the selected
    algorithm visible in the exported surface. The current implementation
    feathers both kinds of routing, so the model can still use different local
    experts without creating artificial seams.
    """
    available = set(candidates)
    fallback = "harmonic" if "harmonic" in available else next(iter(available))

    def row_arrays(row: dict[str, Any] | None) -> tuple[list[str], np.ndarray]:
        names = list((row or {}).get("candidates", plan.default_candidates))
        weights = np.asarray((row or {}).get("weights", plan.default_weights), dtype=np.float32)
        pairs = [(n, float(w)) for n, w in zip(names, weights) if n in available and float(w) > 0.0]
        if not pairs:
            return [fallback], np.array([1.0], dtype=np.float32)
        names = [n for n, _ in pairs]
        weights = np.array([w for _, w in pairs], dtype=np.float32)
        weights /= max(float(weights.sum()), 1.0e-9)
        return names, weights

    def mixture(row: dict[str, Any] | None) -> np.ndarray:
        names, weights = row_arrays(row)
        local = np.zeros(known.shape, dtype=np.float32)
        for name, weight in zip(names, weights):
            local += np.float32(weight) * candidates[name]
        return local

    distance = distance_transform_edt(~known).astype(np.float32)
    # Profile distances belong to the CV lattice. Recompute on this lattice:
    # carrying 400-cell thresholds onto a 950/native grid created contour bands.
    if (~known).any():
        q50, q80 = np.percentile(distance[~known], [50, 80])
    else:
        q50, q80 = 1., 2.
    weights = distance_weights(distance, q50, q80)
    w_near, w_mid, w_far = (weights[k] for k in ("near", "middle", "far"))
    output = sum(weights[k] * mixture(plan.distance_plans.get(k)) for k in weights).astype(np.float32)
    angular = sector_weights(known)
    added = np.zeros_like(output); alpha_sum = np.zeros_like(output)
    # One convex mixture, not an order-dependent succession of replacements.
    for sector, row in plan.sector_plans.items():
        alpha = np.float32(np.clip(row.get("strength", .58), 0., .9)) * angular[int(sector)]
        added += alpha * mixture(row); alpha_sum += alpha
    output = ((1-alpha_sum)*output+added).astype(np.float32)

    output[known] = candidates[fallback][known]

    selected_unique = list(dict.fromkeys(plan.selected_candidates))
    arrays = [candidates[name] for name in selected_unique if name in candidates]
    if len(arrays) >= 2:
        spread = np.nanstd(np.stack(arrays, axis=0), axis=0).astype(np.float32)
    else:
        spread = np.zeros(known.shape, dtype=np.float32)
    uncertainty = spread

    base_uncertainty = np.zeros(known.shape, dtype=np.float32)
    for label_name, weight_map in (("near", w_near), ("middle", w_mid), ("far", w_far)):
        row = plan.distance_plans.get(label_name, {})
        validation = row.get("validation", {})
        base = float(validation.get("p80", plan.estimated_metrics.p80))
        if label_name == "far":
            base = max(base, float(validation.get("p95", plan.estimated_metrics.p95)) * 0.65)
        base_uncertainty += np.float32(base) * weight_map
    uncertainty[~known] += base_uncertainty[~known]
    uncertainty[known] = 0.0
    return output.astype(np.float32), uncertainty.astype(np.float32)


def _full_resolution_feature_refinement(
    surface: SurfaceData, base: np.ndarray, features: list[FeatureData],
    selected_indices: list[int], settings: Settings, rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:

    selected = [i for i in selected_indices if 0 <= i < len(features)][: settings.refinement_max_features]
    if not selected or np.count_nonzero(surface.known) < 1000:
        return base, {"applied": False, "selected_feature_indices": selected}
    known_idx = np.flatnonzero(surface.known.ravel())
    if known_idx.size > settings.refinement_max_samples:
        known_idx = rng.choice(known_idx, settings.refinement_max_samples, replace=False)
    ny, nx = base.shape
    yy, xx = np.indices(base.shape, dtype=np.float32)
    cols_train = [xx.ravel()[known_idx] / max(nx - 1, 1), yy.ravel()[known_idx] / max(ny - 1, 1)]
    stats: list[tuple[float, float]] = []
    arrays: list[np.ndarray] = []
    for i in selected:
        arr = nearest_fill(features[i].values, np.isfinite(features[i].values)).astype(np.float32)
        med = float(np.median(arr)); scl = max(float(np.percentile(arr,95)-np.percentile(arr,5)),1e-6)
        arrays.append(arr); stats.append((med,scl)); cols_train.append(((arr.ravel()[known_idx]-med)/scl).astype(np.float32))
    x_train = np.column_stack(cols_train).astype(np.float64)
    residual_truth = (surface.values - base).ravel()[known_idx].astype(np.float64)
    limit = max(float(np.percentile(np.abs(residual_truth), 97.5)) * 1.25, 1.0)
    residual_truth = np.clip(residual_truth, -limit, limit)
    model = Ridge(alpha=0.08 * x_train.shape[1], fit_intercept=True)
    model.fit(x_train, residual_truth)
    correction = np.empty(base.size, dtype=np.float32)
    chunk = 180000
    flat_x = xx.ravel(); flat_y = yy.ravel()
    for begin in range(0, base.size, chunk):
        finish = min(base.size, begin + chunk)
        cols = [flat_x[begin:finish] / max(nx - 1, 1), flat_y[begin:finish] / max(ny - 1, 1)]
        for arr,(med,scl) in zip(arrays,stats):
            cols.append(((arr.ravel()[begin:finish]-med)/scl).astype(np.float32))
        correction[begin:finish] = model.predict(np.column_stack(cols)).astype(np.float32)
    correction = np.clip(correction.reshape(base.shape), -limit, limit)
    distance = distance_transform_edt(~surface.known).astype(np.float32)
    unknown_dist = distance[~surface.known]
    d70 = float(np.percentile(unknown_dist,70)) if unknown_dist.size else 1.0
    d92 = float(np.percentile(unknown_dist,92)) if unknown_dist.size else max(d70,1.0)
    weight = distance_levels(distance,d70,d92,(.38,.26,.14))
    out = base + weight * correction
    out[surface.known] = surface.values[surface.known]
    names = [features[i].title for i in selected]
    return out.astype(np.float32), {"applied": True, "selected_feature_indices": selected, "selected_features": names, "correction_limit": limit}


def _boundary_relaxation(values: np.ndarray, known: np.ndarray, prediction: np.ndarray, width: int = 12) -> np.ndarray:
    # Continue the measured residual; never replace Z by repeated averaging
    # inside a compact eight-cell strip that blurs detail and ends in a seam.
    from .elliptic_extension import EllipticExtension
    result, diagnostic = EllipticExtension(known).solve(values, prediction)
    if not diagnostic["converged"]:
        raise ValueError("Не сошлось поле согласования с измерениями")
    return result


def _complete_metric_row(metric: dict[str, Any] | None, fallback: dict[str, Any] | None = None) -> dict[str, float]:
    metric = dict(metric or {})
    fallback = dict(fallback or {})
    names = (
        "n", "mae", "p80", "p95", "rmse", "bias", "r2",
        "normalized_mae", "normalized_p80", "normalized_p95", "score",
    )
    out: dict[str, float] = {}
    for name in names:
        value = metric.get(name, fallback.get(name, 0.0))
        try:
            out[name] = float(value)
        except Exception:
            out[name] = float(fallback.get(name, 0.0) or 0.0)
    out["n"] = int(metric.get("n", fallback.get("n", 0)) or 0)
    return out


def _champion_risk(metric: dict[str, Any], worst: float) -> float:
    p80 = float(metric.get("normalized_p80", float("inf")))
    p95 = float(metric.get("normalized_p95", p80))
    r2 = float(metric.get("r2", -1.0))
    bias = abs(float(metric.get("bias", 0.0))) / max(float(metric.get("p80", 1.0)), 1.0)
    return p80 + 0.27 * p95 + 0.20 * float(worst) + 0.11 * max(0.0, 0.55 - r2) + 0.035 * bias


def _quality_rank(metric: dict[str, Any], worst: float) -> int:


    row = _complete_metric_row(metric)
    p80 = float(row.get("normalized_p80", float("inf")))
    p95 = float(row.get("normalized_p95", float("inf")))
    r2 = float(row.get("r2", -1.0))
    w = float(worst)
    if p80 <= 0.12 and p95 <= 0.27 and w <= 0.18 and r2 >= 0.55:
        return 2
    if p80 <= 0.20 and p95 <= 0.42 and w <= 0.30 and r2 >= 0.20:
        return 1
    return 0


def _stage_is_safer(
    candidate_metric: dict[str, Any], candidate_worst: float,
    champion_metric: dict[str, Any], champion_worst: float,
) -> bool:
    candidate = _complete_metric_row(candidate_metric, champion_metric)
    champion = _complete_metric_row(champion_metric)
    c_risk = _champion_risk(candidate, candidate_worst)
    b_risk = _champion_risk(champion, champion_worst)


    if _quality_rank(candidate, candidate_worst) < _quality_rank(champion, champion_worst):
        return False
    p80_ok = candidate["normalized_p80"] <= champion["normalized_p80"] * 1.055
    p95_ok = candidate["normalized_p95"] <= champion["normalized_p95"] * 1.035
    r2_ok = candidate["r2"] >= champion["r2"] - 0.035
    worst_ok = float(candidate_worst) <= float(champion_worst) * 1.045
    decisive_p80 = (
        candidate["normalized_p80"] <= champion["normalized_p80"] * 0.965
        and candidate["normalized_p95"] <= champion["normalized_p95"] * 1.02
        and candidate["r2"] >= champion["r2"] - 0.02
    )
    return bool((c_risk <= b_risk * 0.992 and p80_ok and p95_ok and r2_ok and worst_ok) or decisive_p80)


def _guarded_blend_alpha(
    candidate_metric: dict[str, Any], candidate_worst: float,
    champion_metric: dict[str, Any], champion_worst: float,
) -> tuple[float, dict[str, float], float]:


    c = _complete_metric_row(candidate_metric, champion_metric)
    b = _complete_metric_row(champion_metric)
    if not math.isfinite(_champion_risk(c, candidate_worst)):
        return 0.0, b, float(champion_worst)


    candidate_risk = _champion_risk(c, candidate_worst)
    base_risk = _champion_risk(b, champion_worst)
    base_rank = _quality_rank(b, champion_worst)
    informative = (
        candidate_risk <= base_risk * 0.985
        or c["normalized_p95"] <= b["normalized_p95"] * 0.94
        or c["r2"] >= b["r2"] + 0.055
    )
    if not informative:
        return 0.0, b, float(champion_worst)

    alpha_max = 1.0
    upper_bounds = (
        (c["normalized_p80"], b["normalized_p80"], b["normalized_p80"] * 1.055),
        (c["normalized_p95"], b["normalized_p95"], b["normalized_p95"] * 1.035),
        (float(candidate_worst), float(champion_worst), float(champion_worst) * 1.045),
    )
    for cv, bv, limit in upper_bounds:
        if cv > bv + 1.0e-12:
            alpha_max = min(alpha_max, max(0.0, (limit - bv) / (cv - bv)))

    r2_limit = b["r2"] - 0.035
    if c["r2"] < b["r2"] - 1.0e-12:
        alpha_max = min(alpha_max, max(0.0, (b["r2"] - r2_limit) / (b["r2"] - c["r2"])))
    alpha = float(min(0.90, max(0.0, alpha_max * 0.92)))
    if alpha < 0.12:
        return 0.0, b, float(champion_worst)

    blended = dict(b)
    for name in ("mae", "p80", "p95", "rmse", "bias", "r2", "normalized_mae", "normalized_p80", "normalized_p95", "score"):
        blended[name] = float(b[name] + alpha * (c[name] - b[name]))
    blended["n"] = int(max(b.get("n", 0), c.get("n", 0)))
    blended_worst = float(champion_worst + alpha * (float(candidate_worst) - float(champion_worst)))

    blended["score"] = float(
        blended["normalized_p80"] + 0.28 * blended["normalized_p95"]
        + 0.12 * abs(blended["bias"]) / max(blended["p80"], 1.0)
        + 0.08 * max(0.0, 0.45 - blended["r2"])
    )
    if _quality_rank(blended, blended_worst) < base_rank:
        return 0.0, b, float(champion_worst)
    if _champion_risk(blended, blended_worst) > base_risk * 0.997:
        return 0.0, b, float(champion_worst)
    return alpha, blended, blended_worst


def _project_same_fold_improvement(
    champion_metric: dict[str, Any], champion_worst: float,
    fold_base: dict[str, Any], fold_refined: dict[str, Any],
    fold_base_worst: float, fold_refined_worst: float,
) -> tuple[dict[str, float], float]:


    champion = _complete_metric_row(champion_metric)
    base = _complete_metric_row(fold_base, champion)
    refined = _complete_metric_row(fold_refined, base)
    out = dict(champion)
    for raw, normalized in (("mae", "normalized_mae"), ("p80", "normalized_p80"), ("p95", "normalized_p95"), ("rmse", None)):
        bv = max(abs(float(base.get(raw, 0.0))), 1.0e-9)
        ratio = float(refined.get(raw, bv)) / bv
        ratio = float(np.clip(ratio, 0.45, 1.08))
        out[raw] = float(champion.get(raw, 0.0) * ratio)
        if normalized:
            out[normalized] = float(champion.get(normalized, 0.0) * ratio)
    base_bias = float(base.get("bias", 0.0))
    refined_bias = float(refined.get("bias", base_bias))
    if abs(base_bias) > 1.0e-6:
        out["bias"] = float(champion.get("bias", 0.0) * np.clip(refined_bias / base_bias, -1.25, 1.25))
    else:
        out["bias"] = float(champion.get("bias", 0.0) + 0.35 * (refined_bias - base_bias))
    r2_delta = float(np.clip(refined.get("r2", base.get("r2", 0.0)) - base.get("r2", 0.0), -0.08, 0.35))
    out["r2"] = float(np.clip(champion.get("r2", 0.0) + 0.70 * r2_delta, -1.0, 0.9999))
    out["n"] = int(champion.get("n", 0))
    out["score"] = float(
        out["normalized_p80"] + 0.28 * out["normalized_p95"]
        + 0.12 * abs(out["bias"]) / max(out["p80"], 1.0)
        + 0.08 * max(0.0, 0.45 - out["r2"])
    )
    worst_ratio = float(fold_refined_worst) / max(float(fold_base_worst), 1.0e-9)
    projected_worst = float(champion_worst * np.clip(worst_ratio, 0.55, 1.08))
    return _complete_metric_row(out, champion), projected_worst


def _record_champion_candidate(
    surface_index: int,
    stage: str,
    output: np.ndarray,
    uncertainty: np.ndarray,
    metric: dict[str, Any],
    worst: float,
    champion_outputs: list[np.ndarray],
    champion_uncertainties: list[np.ndarray],
    champion_metrics: list[dict[str, float]],
    champion_worst: list[float],
    champion_stage: list[str],
    champion_history: list[list[dict[str, Any]]],
) -> None:
    completed = _complete_metric_row(metric, champion_metrics[surface_index])
    risk = _champion_risk(completed, worst)
    previous_risk = _champion_risk(champion_metrics[surface_index], champion_worst[surface_index])
    accepted = _stage_is_safer(
        completed, worst,
        champion_metrics[surface_index], champion_worst[surface_index],
    )
    blend_alpha = 0.0
    accepted_metric = completed
    accepted_worst = float(worst)
    accepted_output = np.asarray(output, dtype=np.float32)
    accepted_uncertainty = np.asarray(uncertainty, dtype=np.float32)
    accepted_stage = stage

    if not accepted:
        blend_alpha, blended_metric, blended_worst = _guarded_blend_alpha(
            completed, worst, champion_metrics[surface_index], champion_worst[surface_index]
        )
        if blend_alpha > 0.0:
            accepted = True
            accepted_metric = blended_metric
            accepted_worst = blended_worst
            accepted_output = (
                (1.0 - np.float32(blend_alpha)) * champion_outputs[surface_index]
                + np.float32(blend_alpha) * np.asarray(output, dtype=np.float32)
            ).astype(np.float32)
            accepted_uncertainty = (
                (1.0 - np.float32(blend_alpha)) * champion_uncertainties[surface_index]
                + np.float32(blend_alpha) * np.asarray(uncertainty, dtype=np.float32)
            ).astype(np.float32)
            accepted_stage = f"{stage}_guarded_blend"
            risk = _champion_risk(accepted_metric, accepted_worst)

    champion_history[surface_index].append({
        "stage": stage,
        "selected_stage": accepted_stage if accepted else None,
        "accepted": bool(accepted),
        "guarded_blend_alpha": float(blend_alpha),
        "risk": float(risk),
        "previous_risk": float(previous_risk),
        "validation": accepted_metric if accepted else completed,
        "raw_candidate_validation": completed,
        "worst_fold_normalized_p80": float(accepted_worst if accepted else worst),
        "raw_candidate_worst_fold_normalized_p80": float(worst),
    })
    if accepted:
        champion_outputs[surface_index] = accepted_output.copy()
        champion_uncertainties[surface_index] = accepted_uncertainty.copy()
        champion_metrics[surface_index] = _complete_metric_row(accepted_metric)
        champion_worst[surface_index] = float(accepted_worst)
        champion_stage[surface_index] = accepted_stage

def _restore_champion_state(
    champion_outputs: list[np.ndarray],
    champion_uncertainties: list[np.ndarray],
    champion_metrics: list[dict[str, float]],
    champion_worst: list[float],
    surface_reports: list[dict[str, Any]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:


    outputs = [np.asarray(array, dtype=np.float32).copy() for array in champion_outputs]
    uncertainties = [np.asarray(array, dtype=np.float32).copy() for array in champion_uncertainties]
    for index, row in enumerate(surface_reports):
        row["validation"] = dict(champion_metrics[index])
        row["final_validation_estimate"] = dict(champion_metrics[index])
        row["worst_sector_normalized_p80"] = float(champion_worst[index])
    return outputs, uncertainties


def _project_stratigraphy(
    outputs: list[np.ndarray], surfaces: list[SurfaceData], enabled: bool,
    plateau_guard_enabled: bool = True, max_new_plateau_fraction: float = 0.015,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    if len(outputs) < 2:
        return outputs, {"enabled": False, "relations": [], "crossings_before": 0, "crossings_after": 0}


    order = sorted(range(len(surfaces)), key=lambda i: float(surfaces[i].median))
    sorted_result = [np.asarray(outputs[i], dtype=np.float32).copy() for i in order]
    sorted_surfaces = [surfaces[i] for i in order]
    relations: list[dict[str, Any]] = []
    crossings_before = 0

    for position in range(len(sorted_result) - 1):
        upper = sorted_surfaces[position]
        lower = sorted_surfaces[position + 1]
        overlap = upper.known & lower.known
        if np.count_nonzero(overlap) < 300:
            relations.append({
                "position": position, "upper_index": order[position], "lower_index": order[position + 1],
                "upper": upper.title, "lower": lower.title,
                "active": False, "reason": "Недостаточное перекрытие",
            })
            continue
        raw_gap = lower.values[overlap] - upper.values[overlap]
        positive_fraction = float(np.mean(raw_gap > 0.0))
        if positive_fraction < 0.86:
            relations.append({
                "position": position, "upper_index": order[position], "lower_index": order[position + 1],
                "upper": upper.title, "lower": lower.title,
                "active": False, "reason": "Порядок неустойчив на известных ячейках",
                "positive_fraction": positive_fraction,
            })
            continue
        positive = raw_gap[raw_gap > 0.0]
        p01, p50, p99 = [float(v) for v in np.percentile(positive, [1.0, 50.0, 99.0])]
        floor = max(0.0, min(0.30 * p01, 0.025 * p50))
        ceiling = max(p99 * 1.35, p50 * 1.65, floor + 1.0e-6)
        current_gap = sorted_result[position + 1] - sorted_result[position]
        modifiable = ~(upper.known & lower.known)
        crossings_before += int(np.count_nonzero((current_gap < floor) & modifiable))
        relations.append({
            "position": position, "upper_index": order[position], "lower_index": order[position + 1],
            "upper": upper.title, "lower": lower.title,
            "active": True, "gap_floor": floor, "gap_ceiling": ceiling,
            "positive_fraction": positive_fraction, "median_gap": p50,
        })

    if not enabled:
        plateau_rows = []
        for relation in relations:
            if not relation.get("active"):
                continue
            ui, li = relation["upper_index"], relation["lower_index"]
            mutable = ~(surfaces[ui].known & surfaces[li].known)
            gap = outputs[li] - outputs[ui]
            tolerance = max(0.15, 1.0e-4 * relation["median_gap"])
            near = int(np.count_nonzero(mutable & (np.abs(gap - relation["gap_floor"]) < tolerance)))
            count = max(int(np.count_nonzero(mutable)), 1)
            plateau_rows.append({"upper": relation["upper"], "lower": relation["lower"],
                                 "mutable_cells": count, "near_floor_after": near,
                                 "near_floor_fraction": near / count})
        unsafe = [r for r in plateau_rows if r["near_floor_after"] > 1000
                  and r["near_floor_fraction"] > max_new_plateau_fraction]
        return outputs, {"enabled": False, "applied": False,
                         "status": "BLOCKED_SPATIAL_ARTIFACT" if unsafe else "PREDICTION_ONLY_TOPOLOGY_PENDING",
                         "inferred_order": order, "inferred_titles": [surfaces[i].title for i in order],
                         "relations": relations, "crossings_before": crossings_before,
                         "crossings_after": crossings_before, "floor_plateaus": plateau_rows,
                         "unsafe_intervals": [f"{r['upper']} → {r['lower']}" for r in unsafe]}

    active_positions = [
        position for position, relation in enumerate(relations)
        if relation.get("active")
    ]
    for _iteration in range(48):
        changed = 0
        max_deficit = 0.0
        for sweep in (active_positions, list(reversed(active_positions))):
            for position in sweep:
                relation = relations[position]
                upper_surface = sorted_surfaces[position]
                lower_surface = sorted_surfaces[position + 1]
                upper_map = sorted_result[position]
                lower_map = sorted_result[position + 1]
                floor = np.float32(relation["gap_floor"])
                gap = lower_map - upper_map
                violation = gap < floor
                if not np.any(violation):
                    continue

                deficit = (floor - gap).astype(np.float32)
                max_deficit = max(max_deficit, float(np.max(deficit[violation])))
                upper_known = upper_surface.known
                lower_known = lower_surface.known
                only_upper = violation & upper_known & ~lower_known
                only_lower = violation & ~upper_known & lower_known
                both_unknown = violation & ~upper_known & ~lower_known


                lower_map[only_upper] = upper_map[only_upper] + floor
                upper_map[only_lower] = lower_map[only_lower] - floor
                half = np.float32(0.5) * deficit
                upper_map[both_unknown] -= half[both_unknown]
                lower_map[both_unknown] += half[both_unknown]
                changed += int(np.count_nonzero(only_upper | only_lower | both_unknown))


                upper_map[upper_known] = upper_surface.values[upper_known]
                lower_map[lower_known] = lower_surface.values[lower_known]

        if changed == 0 or max_deficit <= 1.0e-5:
            break

    result: list[np.ndarray] = [np.empty_like(outputs[i], dtype=np.float32) for i in range(len(outputs))]
    for sorted_position, original_index in enumerate(order):
        result[original_index] = sorted_result[sorted_position]
        result[original_index][surfaces[original_index].known] = surfaces[original_index].values[surfaces[original_index].known]


    crossings_after = 0
    for position, relation in enumerate(relations):
        if not relation.get("active"):
            continue
        upper_index = order[position]
        lower_index = order[position + 1]
        upper = surfaces[upper_index]
        lower = surfaces[lower_index]
        gap = result[lower_index] - result[upper_index]
        modifiable = ~(upper.known & lower.known)
        crossings_after += int(np.count_nonzero(
            (gap < float(relation["gap_floor"]) - 1.0e-4) & modifiable
        ))
    plateau_rows: list[dict[str, Any]] = []
    for position, relation in enumerate(relations):
        if not relation.get("active"):
            continue
        ui, li = order[position], order[position + 1]
        mutable = ~(surfaces[ui].known & surfaces[li].known)
        count = max(int(np.count_nonzero(mutable)), 1)
        floor = float(relation["gap_floor"])
        tolerance = max(0.15, 1.0e-4 * float(relation["median_gap"]))
        before_gap = outputs[li] - outputs[ui]
        after_gap = result[li] - result[ui]
        before_plateau = int(np.count_nonzero(mutable & (np.abs(before_gap - floor) < tolerance)))
        after_plateau = int(np.count_nonzero(mutable & (np.abs(after_gap - floor) < tolerance)))
        new_plateau = max(after_plateau - before_plateau, 0)
        plateau_rows.append({
            "upper": surfaces[ui].title, "lower": surfaces[li].title,
            "mutable_cells": count, "near_floor_before": before_plateau,
            "near_floor_after": after_plateau, "new_near_floor": new_plateau,
            "new_fraction": new_plateau / count,
            "near_floor_fraction": after_plateau / count,
        })

    # A pointwise topology repair can flatten a large forecast area exactly
    # onto the minimum gap. Also catch maps which already contain plateaus:
    # comparing only with the input would silently accept a previously
    # projected map when it is passed through this step again.
    unsafe = [row for row in plateau_rows if row["near_floor_after"] > 1000
              and row["near_floor_after"] / row["mutable_cells"] > max_new_plateau_fraction]
    if plateau_guard_enabled and unsafe:
        # The predictive input may itself already contain the artifact. In
        # that case retain it for diagnostics, but explicitly block acceptance.
        return [np.asarray(z, dtype=np.float32).copy() for z in outputs], {
            "enabled": True, "applied": False, "status": "BLOCKED_SPATIAL_ARTIFACT",
            "inferred_order": order,
            "inferred_titles": [surfaces[i].title for i in order],
            "relations": relations,
            "crossings_before": crossings_before,
            "crossings_after": crossings_before,
            "candidate_crossings_after": crossings_after,
            "floor_plateaus": plateau_rows,
            "unsafe_intervals": [f"{row['upper']} → {row['lower']}" for row in unsafe],
            "max_new_plateau_fraction": max_new_plateau_fraction,
            "max_plateau_fraction": max_new_plateau_fraction,
        }
    return result, {
        "enabled": True,
        "applied": True,
        "status": "PROJECTED_WITHOUT_EXTENSIVE_FLOOR_PLATEAUS",
        "inferred_order": order,
        "inferred_titles": [surfaces[i].title for i in order],
        "relations": relations,
        "crossings_before": crossings_before,
        "crossings_after": crossings_after,
        "floor_plateaus": plateau_rows,
        "max_new_plateau_fraction": max_new_plateau_fraction,
        "max_plateau_fraction": max_new_plateau_fraction,
    }

def _assess_stage1_topology(outputs: list[np.ndarray], surfaces: list[SurfaceData],
                            relations: list[dict], max_global: float = .03,
                            max_pair: float = .07) -> dict[str, Any]:
    rows = []
    for relation in relations:
        if not relation.get("active"):
            continue
        ui, li = relation["upper_index"], relation["lower_index"]
        forecast = ~(surfaces[ui].known & surfaces[li].known)
        gap = outputs[li] - outputs[ui]
        count = max(int(np.count_nonzero(forecast)), 1)
        crossings = int(np.count_nonzero(forecast & (gap < relation["gap_floor"])))
        rows.append({"upper": relation["upper"], "lower": relation["lower"],
                     "forecast_cells": count, "crossings": crossings,
                     "crossing_fraction": crossings / count})
    fraction = sum(r["crossings"] for r in rows) / max(sum(r["forecast_cells"] for r in rows), 1)
    feasible = bool(rows and fraction <= max_global and
                    all(r["crossing_fraction"] <= max_pair for r in rows))
    return {"passed": feasible, "crossing_fraction": fraction,
            "max_global_crossing_fraction": max_global, "max_pair_crossing_fraction": max_pair,
            "intervals": rows}


def _save_preview(path: Path, surface: SurfaceData, completed: np.ndarray, uncertainty: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    known_view = np.where(surface.known, surface.values, np.nan)
    for ax, data, title in zip(
        axes, (known_view, completed, uncertainty),
        ("Исходная поверхность", "Достроенная поверхность", "Оценка неопределённости"),
    ):
        image = ax.imshow(data, origin="lower", aspect="auto")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(surface.title)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def _html_report(report: dict[str, Any]) -> str:
    stratigraphy = report.get("stratigraphy", {})
    acceptance = report.get("spatial_acceptance", {})
    if not acceptance.get("ready_for_stage_2"):
        import html
        invalid = report.get("input_validation", {}).get("invalid_inputs", [])
        bad_rays = [f"{r['upper']} → {r['lower']}: локально {100*r.get('worst_local_ray_fraction', r['ray_fraction']):.1f}%"
                    for r in report.get("stage1_boundary_ray_guard", {}).get("intervals", []) if r.get("blocked")]
        bad_topology = [f"пересечения {r['upper']} → {r['lower']}: {100*r['crossing_fraction']:.1f}%"
                        for r in report.get("stage1_topology_feasibility", {}).get("intervals", [])
                        if r["crossing_fraction"] > .07]
        reasons = "; ".join([*(r["name"] for r in invalid), *bad_rays, *bad_topology])
        if acceptance.get("reason") == "BLOCKED_TOO_MANY_CROSSINGS":
            fraction = report.get("stage1_topology_feasibility", {}).get("crossing_fraction", 0)
            reasons += f"; всего пересечений {100*fraction:.1f}% ячеек интервалов"
        topology_notice = (
            "<section><b>НЕ ПРИНЯТО: Stage 1 нельзя передавать в Stage 2.</b> "
            + html.escape(str(acceptance.get("reason"))) + ". "
            + html.escape(reasons) + ". Карты сохранены для диагностики.</section>"
        )
    else:
        topology_notice = ""
    rows = []
    details = []
    for surface in report["surfaces"]:
        exp = surface.get("field_experiment", {})
        gain = exp.get("transform_gain_percent")
        gain_text = "—" if gain is None else f"{gain:+.1f}%"
        refinement = surface.get("masked_extrapolation_refinement", {})
        refine_gain = refinement.get("validation_gain_percent")
        refine_text = "не принято"
        if refinement.get("applied"):
            refine_text = f"{refinement.get('method', 'модель')}: +{float(refine_gain or 0.0):.1f}%"
        joint = surface.get("joint_surface_refinement", {})
        joint_gain = joint.get("validation_gain_percent")
        joint_text = "не принято"
        if joint.get("applied"):
            shrink = float(joint.get("safe_crossfit_shrink", 1.0) or 0.0)
            joint_text = f"безопасный ансамбль: +{float(joint_gain or 0.0):.1f}%, сила {shrink:.2f}"
        target = surface.get("target_aware_refinement", {})
        target_gain = target.get("validation_gain_percent")
        target_text = "не принято"
        if target.get("applied"):
            shrink = float(target.get("safe_crossfit_shrink", 1.0) or 0.0)
            reliability = float(target.get("aoa_target_median_reliability", 1.0) or 0.0)
            target_text = f"target-aware: +{float(target_gain or 0.0):.1f}%, сила {shrink:.2f}, AOA {reliability:.2f}"
        stack = surface.get("full_stack_refinement", {})
        stack_gain = stack.get("validation_gain_percent")
        stack_text = "не принято"
        if stack.get("applied"):
            shrink = float(stack.get("safe_crossfit_shrink", 1.0) or 0.0)
            detail = stack.get("native_detail_transfer", {})
            detail_text = " + detail 100 м" if detail.get("applied") else ""
            stack_text = f"Super Learner: +{float(stack_gain or 0.0):.1f}%, сила {shrink:.2f}{detail_text}"
        sector = surface.get("sector_crossfit_refinement", {})
        calibration = sector.get("hard_fold_residual_calibration", {})
        sector_text = "не принято"
        if sector.get("applied"):
            sector_text = f"sector cross-fit: +{float(sector.get('validation_gain_percent', 0.0)):.1f}%"
            if calibration.get("applied"):
                sector_text += (
                    f"; hard-fold калибровка +{float(calibration.get('worst_fold_gain_percent', 0.0)):.2f}% "
                    f"({calibration.get('mode', '—')}, beta {float(calibration.get('beta', 0.0)):.2f})"
                )
        interval = surface.get("interval_thickness_refinement", {})
        interval_text = "не запускался"
        if interval.get("applied"):
            interval_text = (
                f"интервальная толщина: +{float(interval.get('validation_gain_percent', 0.0)):.1f}%, "
                f"худший fold +{float(interval.get('worst_fold_gain_percent', 0.0)):.1f}%"
            )
        elif interval:
            interval_text = "не принято"
        integrated = surface.get("integrated_final_refinement", {})
        integrated_text = "не принято"
        if integrated.get("applied"):
            integrated_text = (
                f"locked benchmark: +{float(integrated.get('validation_gain_percent', 0.0)):.1f}%, "
                f"alpha {float(integrated.get('safe_alpha', 0.0)):.2f}"
            )
        champion_text = str(surface.get("champion_registry", {}).get("selected_stage", "—"))
        artifact = surface.get("artifact_guard", {})
        seam_diag = artifact.get("seam", {}) if isinstance(artifact, dict) else {}
        stripe_diag = artifact.get("stripe", {}) if isinstance(artifact, dict) else {}
        artifact_parts = []
        if seam_diag.get("applied"):
            before_ratio = float(seam_diag.get("before", {}).get("ratio", 0.0))
            after_ratio = float(seam_diag.get("after", {}).get("ratio", 0.0))
            artifact_parts.append(f"шов {before_ratio:.2f}→{after_ratio:.2f}")
        if stripe_diag.get("applied"):
            artifact_parts.append(f"полосы: {stripe_diag.get('orientation', '—')}")
        artifact_text = "; ".join(artifact_parts) if artifact_parts else "не требовалось"
        rows.append(
            "<tr>"
            f"<td>{surface['title']}</td>"
            f"<td><b>{surface['quality']}</b></td>"
            f"<td>{surface['validation']['normalized_p80']:.3f}</td>"
            f"<td>{surface['validation']['normalized_p95']:.3f}</td>"
            f"<td>{surface['validation']['r2']:.3f}</td>"
            f"<td>{gain_text}</td>"
            f"<td>{refine_text}</td>"
            f"<td>{joint_text}</td>"
            f"<td>{target_text}</td>"
            f"<td>{stack_text}</td>"
            f"<td>{sector_text}</td>"
            f"<td>{interval_text}</td>"
            f"<td>{champion_text}</td>"
            f"<td>{integrated_text}</td>"
            f"<td>{artifact_text}</td>"
            f"<td><a href='previews/{Path(surface['preview']).name}'>открыть</a></td>"
            "</tr>"
        )
        selected_features = refinement.get("selected_features", [])
        features_text = "—" if not selected_features else ", ".join(selected_features[:18])
        base_val = refinement.get("base_validation", {})
        refined_val = refinement.get("refined_validation", {})
        validation_text = "Поправка не прошла независимый no-regression gate и не была применена."
        if refinement.get("applied"):
            validation_text = (
                f"Masked-extrapolation уточнение принято: норм. P80 "
                f"{float(base_val.get('normalized_p80', 0.0)):.3f} → "
                f"{float(refined_val.get('normalized_p80', 0.0)):.3f}; "
                f"худший контрольный вырез "
                f"{float(refinement.get('base_worst_fold_normalized_p80', 0.0)):.3f} → "
                f"{float(refinement.get('refined_worst_fold_normalized_p80', 0.0)):.3f}."
            )
        joint_validation_text = "Совместная модель не была принята для этой поверхности."
        if joint.get("applied"):
            joint_validation_text = (
                f"Совместная модель принята: норм. P80 "
                f"{float(joint.get('base_validation', {}).get('normalized_p80', 0.0)):.3f} → "
                f"{float(joint.get('refined_validation', {}).get('normalized_p80', 0.0)):.3f}; "
                f"худший вырез {float(joint.get('base_worst_fold_normalized_p80', 0.0)):.3f} → "
                f"{float(joint.get('refined_worst_fold_normalized_p80', 0.0)):.3f}; "
                f"калибровка силы {float(joint.get('safe_crossfit_shrink', 1.0) or 0.0):.2f}."
            )
        target_validation_text = "Target-aware этап не был принят для этой поверхности."
        if target.get("applied"):
            target_validation_text = (
                f"Target-aware этап принят: норм. P80 "
                f"{float(target.get('base_validation', {}).get('normalized_p80', 0.0)):.3f} → "
                f"{float(target.get('refined_validation', {}).get('normalized_p80', 0.0)):.3f}; "
                f"худший вырез {float(target.get('base_worst_fold_normalized_p80', 0.0)):.3f} → "
                f"{float(target.get('refined_worst_fold_normalized_p80', 0.0)):.3f}; "
                f"калибровка силы {float(target.get('safe_crossfit_shrink', 1.0) or 0.0):.2f}; "
                f"медианная применимость AOA {float(target.get('aoa_target_median_reliability', 1.0) or 0.0):.2f}."
            )
        stack_validation_text = "Full-stack Super Learner не был принят для этой поверхности."
        if stack.get("applied"):
            detail = stack.get("native_detail_transfer", {})
            detail_note = ""
            if detail.get("applied"):
                detail_note = f" Native detail transfer принят: +{float(detail.get('validation_gain_percent', 0.0)):.1f}%."
            stack_validation_text = (
                f"Nested spatial Super Learner принят: норм. P80 "
                f"{float(stack.get('base_validation', {}).get('normalized_p80', 0.0)):.3f} → "
                f"{float(stack.get('refined_validation', {}).get('normalized_p80', 0.0)):.3f}; "
                f"худший вырез {float(stack.get('base_worst_fold_normalized_p80', 0.0)):.3f} → "
                f"{float(stack.get('refined_worst_fold_normalized_p80', 0.0)):.3f}; "
                f"калибровка силы {float(stack.get('safe_crossfit_shrink', 0.0)):.2f}." + detail_note
            )
        sector_validation_text = "Sector cross-fit не запускался или не прошёл champion gate."
        if sector.get("applied"):
            sector_validation_text = (
                f"Sector cross-fit принят: норм. P80 "
                f"{float(sector.get('base_validation', {}).get('normalized_p80', 0.0)):.3f} → "
                f"{float(sector.get('refined_validation', {}).get('normalized_p80', 0.0)):.3f}; "
                f"худший fold {float(sector.get('base_worst_fold_normalized_p80', 0.0)):.3f} → "
                f"{float(sector.get('refined_worst_fold_normalized_p80', 0.0)):.3f}."
            )
            if calibration.get("applied"):
                sector_validation_text += (
                    f" Остаточная hard-fold калибровка: режим {calibration.get('mode')}, "
                    f"beta {float(calibration.get('beta', 0.0)):.2f}, "
                    f"улучшение худшего fold {float(calibration.get('worst_fold_gain_percent', 0.0)):.2f}%."
                )
        interval_validation_text = "Интервальная модель не запускалась или не прошла champion gate."
        if interval.get("applied"):
            interval_validation_text = (
                f"Двойной консенсус толщин принят: норм. P80 "
                f"{float(interval.get('base_validation', {}).get('normalized_p80', 0.0)):.3f} → "
                f"{float(interval.get('refined_validation', {}).get('normalized_p80', 0.0)):.3f}; "
                f"худший fold {float(interval.get('base_worst_fold_normalized_p80', 0.0)):.3f} → "
                f"{float(interval.get('refined_worst_fold_normalized_p80', 0.0)):.3f}; "
                f"верхний сосед: {interval.get('upper_surface') or '—'}; "
                f"нижний сосед: {interval.get('lower_surface') or '—'}."
            )
        integrated_validation_text = "Единый locked benchmark оставил текущего champion без изменений."
        if integrated.get("applied"):
            integrated_validation_text = (
                f"Locked benchmark принят: норм. P80 "
                f"{float(integrated.get('base_validation', {}).get('normalized_p80', 0.0)):.3f} → "
                f"{float(integrated.get('refined_validation', {}).get('normalized_p80', 0.0)):.3f}; "
                f"веса экспертов неотрицательны и суммируются до 1; alpha "
                f"{float(integrated.get('safe_alpha', 0.0)):.2f}."
            )
        details.append(
            f"<section><h2>{surface['title']}</h2>"
            f"<p>{exp.get('conclusion', '')}</p>"
            f"<p><b>Выбранные механизмы:</b> {', '.join(surface['selected_candidates'])}</p>"
            f"<p><b>Полноразмерное уточнение:</b> {validation_text}</p>"
            f"<p><b>Совместная модель поверхностей:</b> {joint_validation_text}</p>"
            f"<p><b>Target-aware перенос в неизвестную область:</b> {target_validation_text}</p>"
            f"<p><b>Финальный пространственный Super Learner:</b> {stack_validation_text}</p>"
            f"<p><b>Секторная модель и hard-fold калибровка:</b> {sector_validation_text}</p>"
            f"<p><b>Консенсус интервальных толщин:</b> {interval_validation_text}</p>"
            f"<p><b>Выбранный champion до финализации:</b> {champion_text}</p>"
            f"<p><b>Единый locked benchmark:</b> {integrated_validation_text}</p>"
            f"<p><b>Контроль швов и полос:</b> {artifact_text}. "
            f"Известные ячейки после коррекции сохранены: {'да' if artifact.get('known_cells_preserved', True) else 'нет'}.</p>"
            f"<p><b>Отобранные трансформанты:</b> {features_text}</p>"
            f"<p><b>Заполнено ячеек:</b> {surface.get('predicted_cells', 0):,}. "
            f"<b>Исходные значения сохранены:</b> {'да' if surface.get('known_cells_preserved') else 'нет'}.</p>"
            f"<p><a href='maps/{Path(surface['completed_map']).name}'>GRD поверхности</a> · "
            f"<a href='uncertainty/{Path(surface['uncertainty_map']).name}'>GRD неопределённости</a></p></section>"
        )
    return f"""<!doctype html><html lang='ru'><head><meta charset='utf-8'>
<title>Отчёт восстановления структурных поверхностей</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;background:#f6f7f6;color:#18221e;margin:28px}}
h1{{margin-bottom:4px;color:#0D3A35}} h2{{color:#0D3A35}} .note{{color:#5b6862;max-width:1100px}}
table{{border-collapse:collapse;width:100%;background:white;margin-top:22px}}
th,td{{padding:10px 12px;border-bottom:1px solid #dfe5e1;text-align:left;vertical-align:top}}th{{background:#edf2ef}}
section{{background:white;padding:14px 18px;margin-top:14px;border-radius:6px}}a{{color:#276152}}</style></head><body>
<h1>Восстановление структурных поверхностей</h1>
{topology_notice}
<p class='note'>Система обучалась только на известных ячейках. Каждый этап сначала попадает в реестр champion и не может заменить более сильную карту без подтверждённого улучшения. Финальный locked benchmark использует одинаковые контрольные маски для residual-kriging, low-rank coregionalization, модели межгоризонтных толщин и индивидуальных трансформант. Веса являются строгой convex-смесью с явным вариантом no-change.</p>
<p>Целевая матрица: <b>{report['target_grid']['nx']}×{report['target_grid']['ny']}</b>. Устройство: <b>{report['runtime']['device']}</b>. Время: {report['elapsed_seconds']:.1f} с.</p>
<table><thead><tr><th>Поверхность</th><th>Итог</th><th>норм. P80</th><th>норм. P95</th><th>R²</th><th>Прирост полей</th><th>Индивидуальное уточнение</th><th>Совместное уточнение</th><th>Target-aware этап</th><th>Full-stack ансамбль</th><th>Sector + hard-fold</th><th>Интервальные толщины</th><th>Champion</th><th>Locked final</th><th>Швы / полосы</th><th>Карта</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>{''.join(details)}</body></html>"""


def _families_needed_for_selection(selection: SelectionPlan, planned: set[str]) -> set[str]:
    names = set(selection.selected_candidates)
    needed: set[str] = set()
    if "rbf" in names:
        needed.add("rbf")
    if any(name.startswith("feature_") and name not in {"feature_linear", "feature_spectral"} for name in names):
        needed.add("feature_boost")
    if any(name.startswith("anisotropic_") and any(tag in name for tag in ("minus", "plus", "cross")) for name in names):
        needed.add("extra_anisotropy")
    if "neural_residual" in names:
        needed.add("neural_residual")
    return needed & set(planned)


def run_project(
    project_path: str | Path,
    progress: ProgressCallback | None = None,
    log: LogCallback | None = None,
    cancel_flag: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    started = time.time()
    raw_project=json.loads(Path(project_path).read_text(encoding='utf-8-sig'))
    if Settings.from_dict(raw_project.get('settings')).joint_stack_enabled:
        from .coherent_pipeline import run_joint_project
        return run_joint_project(project_path, progress, log, cancel_flag)
    project = _load_project(project_path, log)
    settings = project.settings


    settings.persistent_champion_vault_enabled = False
    persistent_candidates: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(settings.random_seed)
    output_root = project.output_dir
    maps_dir = output_root / "maps"
    uncertainty_dir = output_root / "uncertainty"
    previews_dir = output_root / "previews"
    diagnostics_dir = output_root / "diagnostics"
    for folder in (maps_dir, uncertainty_dir, previews_dir, diagnostics_dir):
        folder.mkdir(parents=True, exist_ok=True)
    total_steps = 15 + len(project.surfaces) * 4
    step = 0
    _progress(step, total_steps, "Подготовка исходных сеток", progress)

    validation_shape = _coarse_shape(project.target_header.shape, settings.validation_max_dim)
    coarse_values: list[np.ndarray] = []
    coarse_masks: list[np.ndarray] = []
    for surface in project.surfaces:
        values, known = _downsample_surface(surface.values, surface.known, validation_shape)
        coarse_values.append(values)
        coarse_masks.append(known)
    coarse_features = [_downsample_feature(feature.values, validation_shape) for feature in project.features]
    static_bases = [
        _harmonic_fill(values, mask, iterations=230, tolerance=1.8e-3)
        for values, mask in zip(coarse_values, coarse_masks)
    ]
    step += 1
    _progress(step, total_steps, "Сформированы пространственные контрольные области", progress)

    quick_bundles: list[ValidationBundle | None] = []
    quick_plans: list[SelectionPlan | None] = []
    target_profiles: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for index, surface in enumerate(project.surfaces):
        _check_cancel(cancel_flag)
        folds, profile = _make_folds(coarse_masks[index], coarse_features)
        target_profiles.append(profile)
        if not folds:
            quick_bundles.append(None)
            quick_plans.append(None)
            diagnostics.append({
                "surface_id": surface.surface_id, "title": surface.title,
                "quick_normalized_p80": 0.0, "quick_r2": 1.0,
                "feature_signal": 0.0, "gpu_available": _gpu_status()[0],
                "reason": "Поверхность уже заполнена полностью",
            })
            continue
        _log(f"Быстрый поиск: {surface.title}", log)
        bundle = _evaluate_surface(
            index, coarse_values, coarse_masks, static_bases, coarse_features,
            folds, profile, settings, rng, None, log, cancel_flag,
        )
        selection = _select_plan(bundle, surface.robust_scale)
        quick_bundles.append(bundle)
        quick_plans.append(selection)
        worst_sector, worst_fold = _plan_worst_normalized_p80(bundle, selection, surface.robust_scale)
        worst = max(worst_sector, worst_fold)
        diagnostics.append({
            "surface_id": surface.surface_id, "title": surface.title,
            "quick_normalized_p80": selection.estimated_metrics.normalized_p80,
            "quick_normalized_p95": selection.estimated_metrics.normalized_p95,
            "quick_r2": selection.estimated_metrics.r2,
            "worst_sector_normalized_p80": worst,
            "missing_distance_quantiles": profile.get("distance_quantiles"),
            "sector_fractions": profile.get("sector_fractions"),
            **bundle.diagnostics,
        })
        step += 1
        _progress(step, total_steps, f"Первичное обучение: {surface.title}", progress)

    _check_cancel(cancel_flag)


    deterministic_plan = fallback_plan(diagnostics, settings.ollama_model)
    if settings.use_ollama:
        try:
            advisory_plan = request_plan(diagnostics, settings.ollama_model)
            deterministic_plan.notes = list(deterministic_plan.notes) + [
                "Qwen advisory: " + note for note in advisory_plan.notes[:8]
            ]
            deterministic_plan.source = "deterministic-production+qwen-advisory"
        except Exception as exc:
            deterministic_plan.notes = list(deterministic_plan.notes) + [f"Qwen advisory unavailable: {exc}"]
    agent_plan = deterministic_plan
    (diagnostics_dir / "agent_plan.json").write_text(
        json.dumps(asdict(agent_plan), ensure_ascii=False, indent=2), encoding="utf-8",
    )
    step += 1
    _progress(step, total_steps, "Сформирован расширенный план обучения", progress)

    final_bundles: list[ValidationBundle | None] = []
    final_plans: list[SelectionPlan | None] = []
    for index, surface in enumerate(project.surfaces):
        bundle = quick_bundles[index]
        selection = quick_plans[index]
        if bundle is None or selection is None:
            final_bundles.append(bundle)
            final_plans.append(selection)
            continue
        worst_sector, worst_fold = _plan_worst_normalized_p80(bundle, selection, surface.robust_scale)
        quick_quality = _quality_label(selection.estimated_metrics, max(worst_sector, worst_fold))
        heavy_plan = agent_plan.surface_plans.get(surface.surface_id, {})
        families = set(heavy_plan.get("heavy_families", []))


        if families:
            _log(f"Расширенное обучение: {surface.title}", log)
            folds, profile = _make_folds(coarse_masks[index], coarse_features)
            expanded = _evaluate_surface(
                index, coarse_values, coarse_masks, static_bases, coarse_features,
                folds, profile, settings, rng, heavy_plan, log, cancel_flag,
            )
            expanded_selection = _select_plan(expanded, surface.robust_scale)
            quick_sector, quick_fold = _plan_worst_normalized_p80(bundle, selection, surface.robust_scale)
            expanded_sector, expanded_fold = _plan_worst_normalized_p80(expanded, expanded_selection, surface.robust_scale)
            quick_risk = max(selection.estimated_metrics.normalized_p80, quick_sector, quick_fold)
            expanded_risk = max(expanded_selection.estimated_metrics.normalized_p80, expanded_sector, expanded_fold)
            if (
                expanded_risk <= quick_risk * 1.03 and
                expanded_selection.estimated_metrics.score <= selection.estimated_metrics.score * 1.04
            ):
                bundle, selection = expanded, expanded_selection
        final_bundles.append(bundle)
        final_plans.append(selection)
        step += 1
        _progress(step, total_steps, f"Модель выбрана: {surface.title}", progress)

    model_shape = _coarse_shape(project.target_header.shape, settings.model_max_dim)
    model_values: list[np.ndarray] = []
    model_masks: list[np.ndarray] = []
    for surface in project.surfaces:
        values, known = _downsample_surface(surface.values, surface.known, model_shape)
        model_values.append(values)
        model_masks.append(known)
    model_features = [_downsample_feature(feature.values, model_shape) for feature in project.features]
    model_bases = [
        _harmonic_fill(values, mask, iterations=340, tolerance=1.2e-3)
        for values, mask in zip(model_values, model_masks)
    ]
    step += 1
    _progress(step, total_steps, "Обучение на рабочей сетке", progress)

    coarse_outputs: list[np.ndarray] = []
    coarse_uncertainties: list[np.ndarray] = []
    selected_feature_indices_by_surface: list[list[int]] = []
    surface_reports: list[dict[str, Any]] = []
    for index, surface in enumerate(project.surfaces):
        _check_cancel(cancel_flag)
        selection = final_plans[index]
        bundle = final_bundles[index]
        if selection is None or bundle is None or not (~model_masks[index]).any():
            completed = nearest_fill(model_values[index], model_masks[index])
            uncertainty = np.zeros(model_shape, dtype=np.float32)
            metrics = Metrics(0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0)
            selected_candidates = ["Исходная сетка уже заполнена"]
            selected_feature_indices: list[int] = []
            worst_sector = 0.0
            candidate_rows: dict[str, Any] = {}
        else:
            heavy_plan = agent_plan.surface_plans.get(surface.surface_id, {})
            planned_families = set(heavy_plan.get("heavy_families", []))
            final_families = _families_needed_for_selection(selection, planned_families)
            candidate_arrays, meta = _candidate_bank(
                index, model_values, model_masks, model_bases, model_features,
                model_masks[index], settings, rng,
                final_families,
                list(heavy_plan.get("polynomial_degrees", [1, 2])),
                list(heavy_plan.get("anisotropy_ratios", [0.62, 0.80])),
            )
            selected_feature_indices = list(meta.get("selected_feature_indices", []))
            completed, uncertainty = _blend_full_candidates(
                candidate_arrays, selection, model_masks[index], target_profiles[index],
            )
            completed[model_masks[index]] = model_values[index][model_masks[index]]
            metrics = selection.estimated_metrics
            selected_candidates = selection.selected_candidates
            worst_sector, worst_fold = _plan_worst_normalized_p80(bundle, selection, surface.robust_scale)
            worst_sector = max(worst_sector, worst_fold)
            candidate_rows = {
                name: {
                    "rank": _candidate_rank(validation),
                    "metrics": _metric_row(validation.metrics),
                    "fold_metrics": validation.fold_metrics,
                    "distance_metrics": validation.distance_metrics,
                    "sector_metrics": validation.sector_metrics,
                }
                for name, validation in bundle.validations.items()
            }
        coarse_outputs.append(completed.astype(np.float32))
        coarse_uncertainties.append(uncertainty.astype(np.float32))
        selected_feature_indices_by_surface.append(selected_feature_indices)
        surface_reports.append({
            "surface_id": surface.surface_id, "title": surface.title,
            "validation": _metric_row(metrics),
            "worst_sector_normalized_p80": float(worst_sector),
            "quality": _quality_label(metrics, worst_sector),
            "selected_candidates": selected_candidates,
            "selection": asdict(selection) if selection is not None else None,
            "candidate_validation": candidate_rows,
            "target_profile": target_profiles[index],
            "field_experiment": _field_experiment_summary(bundle, selection),
        })
        step += 1
        _progress(step, total_steps, f"Достроена {surface.title}", progress)

    full_outputs: list[np.ndarray] = []
    full_uncertainties: list[np.ndarray] = []
    base_stage_outputs: list[np.ndarray] = []
    base_stage_uncertainties: list[np.ndarray] = []
    for surface_index, (surface, coarse, coarse_unc) in enumerate(zip(project.surfaces, coarse_outputs, coarse_uncertainties)):
        full = _resize(coarse, project.target_header.shape, order=1).astype(np.float32)
        uncertainty = np.maximum(0.0, _resize(coarse_unc, project.target_header.shape, order=1)).astype(np.float32)
        if settings.native_candidate_evaluation and final_plans[surface_index] is not None:
            selection=final_plans[surface_index]
            families=_families_needed_for_selection(selection,{'extra_anisotropy','rbf','feature_boost'})
            bank,meta=_candidate_bank(surface_index,[s.values for s in project.surfaces],
                [s.known for s in project.surfaces],[],[f.values for f in project.features],
                surface.known,settings,rng,families)
            full,uncertainty=_blend_full_candidates(bank,selection,surface.known,target_profiles[surface_index])
            del bank
            surface_reports[surface_index]['native_candidate_evaluation']={'applied':True,
                'prediction_grid':project.target_header.to_dict(),'feature_indices':meta.get('selected_feature_indices',[])}
        refinement = {"applied": False}
        before_refinement = full.copy()
        if settings.full_resolution_refinement and (~surface.known).any():
            _log(f"Masked refinement start: {surface.title}", log)
            refined = refine_extrapolation(
                surface.values, surface.known, full,
                [feature.values for feature in project.features],
                [feature.title for feature in project.features],
                surface.robust_scale,
                seed=settings.random_seed + 101 * surface_index,
                max_dim=settings.masked_refinement_max_dim,
                max_features=settings.masked_refinement_max_features,
                max_rows_per_fold=settings.masked_refinement_rows_per_fold,
                allow_neural=settings.enable_neural_candidate,
                use_gpu=settings.use_gpu_automatically,
            )
            full = refined.values
            refinement = refined.diagnostics
            if refinement.get("applied"):
                delta = np.abs(full - before_refinement).astype(np.float32)
                unknown = ~surface.known
                refined_validation = refinement.get("refined_validation", {})
                p80_floor = float(refined_validation.get("p80", surface_reports[surface_index]["validation"].get("p80", 0.0)))
                p95_floor = float(refined_validation.get("p95", surface_reports[surface_index]["validation"].get("p95", p80_floor)))
                distance = distance_transform_edt(unknown).astype(np.float32)
                d80 = float(np.percentile(distance[unknown], 80)) if np.any(unknown) else 1.0
                floor = np.full(full.shape, p80_floor, dtype=np.float32)
                floor[distance > d80] = max(p80_floor, 0.65 * p95_floor)
                uncertainty[unknown] = np.maximum(uncertainty[unknown], floor[unknown] + 0.35 * delta[unknown])
                refinement["native_delta_p80"] = float(np.percentile(delta[unknown], 80))
                refinement["native_delta_p95"] = float(np.percentile(delta[unknown], 95))
            _log(f"Masked refinement done: {surface.title}; applied={refinement.get('applied')}", log)
        full = _boundary_relaxation(surface.values, surface.known, full, width=8)
        full[surface.known] = surface.values[surface.known]
        uncertainty[surface.known] = 0.0
        # The baseline champion includes mandatory calibration and immutable
        # samples. Equal predictive scores cannot restore an uncalibrated map.
        base_stage_outputs.append(full.copy())
        base_stage_uncertainties.append(uncertainty.copy())
        surface_reports[surface_index]["masked_extrapolation_refinement"] = refinement
        if refinement.get("applied"):
            surface_reports[surface_index]["final_validation_estimate"] = refinement.get("refined_validation")
        else:
            surface_reports[surface_index]["final_validation_estimate"] = surface_reports[surface_index].get("validation")
        full_outputs.append(full)
        full_uncertainties.append(uncertainty)
        step += 1
        _progress(step, total_steps, f"Полноразмерное уточнение: {surface.title}", progress)


    champion_outputs = [array.copy() for array in base_stage_outputs]
    champion_uncertainties = [array.copy() for array in base_stage_uncertainties]
    champion_metrics = [_complete_metric_row(row.get("validation")) for row in surface_reports]
    champion_worst = [float(row.get("worst_sector_normalized_p80", 0.0)) for row in surface_reports]
    champion_stage = ["spatial_base" for _ in surface_reports]
    champion_history: list[list[dict[str, Any]]] = []
    for metric, worst in zip(champion_metrics, champion_worst):
        champion_history.append([{
            "stage": "spatial_base", "accepted": True,
            "risk": float(_champion_risk(metric, worst)),
            "previous_risk": None, "validation": metric,
            "worst_fold_normalized_p80": float(worst),
        }])


    for index, (surface, output, uncertainty, row) in enumerate(zip(
        project.surfaces, full_outputs, full_uncertainties, surface_reports
    )):
        refinement = row.get("masked_extrapolation_refinement", {})
        metric = refinement.get("refined_validation") if refinement.get("applied") else row.get("validation")
        worst = float(refinement.get("refined_worst_fold_normalized_p80", row.get("worst_sector_normalized_p80", 0.0)))
        _record_champion_candidate(
            index, "masked_extrapolation", output, uncertainty, metric, worst,
            champion_outputs, champion_uncertainties, champion_metrics, champion_worst,
            champion_stage, champion_history,
        )

    full_outputs, full_uncertainties = _restore_champion_state(
        champion_outputs, champion_uncertainties, champion_metrics, champion_worst, surface_reports
    )

    joint_diagnostics: dict[str, Any] = {"applied": False, "reason": "Совместное уточнение отключено"}
    if settings.joint_refinement_enabled and len(project.surfaces) >= 2 and any((~surface.known).any() for surface in project.surfaces):
        _log("Совместная модель: обучение по всем поверхностям и локальным окнам трансформант", log)
        preferred_rows = [
            list(row.get("masked_extrapolation_refinement", {}).get("feature_selection", []))
            for row in surface_reports
        ]
        joint_result = joint_refine_surfaces(
            [surface.values for surface in project.surfaces],
            [surface.known for surface in project.surfaces],
            full_outputs,
            [feature.values for feature in project.features],
            [feature.title for feature in project.features],
            [surface.robust_scale for surface in project.surfaces],
            [surface.title for surface in project.surfaces],
            preferred_feature_rows=preferred_rows,
            seed=settings.random_seed + 7001,
            max_dim=settings.joint_refinement_max_dim,
            max_features=settings.joint_refinement_max_features,
            max_rows_per_fold=settings.joint_refinement_rows_per_fold,
            allow_neural=settings.enable_neural_candidate,
            use_gpu=settings.use_gpu_automatically,
        )
        joint_diagnostics = joint_result.diagnostics
        joint_surface_rows = list(joint_diagnostics.get("surfaces", []))
        if joint_diagnostics.get("applied"):
            updated_outputs: list[np.ndarray] = []
            for index, (surface, before, after, uncertainty, row) in enumerate(zip(
                project.surfaces, full_outputs, joint_result.values, full_uncertainties, surface_reports
            )):
                surface_diag = joint_surface_rows[index] if index < len(joint_surface_rows) else {"applied": False}
                row["joint_surface_refinement"] = surface_diag
                if surface_diag.get("applied"):
                    delta = np.abs(after - before).astype(np.float32)
                    unknown = ~surface.known
                    validation = dict(surface_diag.get("refined_validation", {}))
                    row["validation_before_joint"] = row.get("validation")
                    if validation:
                        row["validation"] = validation
                        row["final_validation_estimate"] = validation
                        worst = float(surface_diag.get("refined_worst_fold_normalized_p80", row.get("worst_sector_normalized_p80", 0.0)))
                        row["worst_sector_normalized_p80"] = worst
                        try:
                            metric_object = Metrics(
                                int(validation.get("n", 0)), float(validation.get("mae", 0.0)),
                                float(validation.get("p80", 0.0)), float(validation.get("p95", 0.0)),
                                float(validation.get("rmse", 0.0)), float(validation.get("bias", 0.0)),
                                float(validation.get("r2", 0.0)), float(validation.get("normalized_mae", 0.0)),
                                float(validation.get("normalized_p80", 0.0)), float(validation.get("normalized_p95", 0.0)),
                                float(validation.get("score", 0.0)),
                            )
                            row["quality"] = _quality_label(metric_object, worst)
                        except Exception:
                            pass
                    p80_floor = float(validation.get("p80", row.get("validation", {}).get("p80", 0.0)))
                    p95_floor = float(validation.get("p95", max(p80_floor, 0.0)))
                    distance = distance_transform_edt(unknown).astype(np.float32)
                    d80 = float(np.percentile(distance[unknown], 80)) if np.any(unknown) else 1.0
                    floor = np.full(after.shape, p80_floor, dtype=np.float32)
                    floor[distance > d80] = max(p80_floor, 0.65 * p95_floor)
                    uncertainty[unknown] = np.maximum(uncertainty[unknown], floor[unknown] + 0.30 * delta[unknown])
                else:
                    row["joint_surface_refinement"] = surface_diag
                relaxed = _boundary_relaxation(surface.values, surface.known, after, width=6)
                relaxed[surface.known] = surface.values[surface.known]
                updated_outputs.append(relaxed.astype(np.float32))
            full_outputs = updated_outputs
        else:
            for index, row in enumerate(surface_reports):
                row["joint_surface_refinement"] = joint_surface_rows[index] if index < len(joint_surface_rows) else {
                    "applied": False, "reason": joint_diagnostics.get("reason", "Совместная модель не принята")
                }
        for index, (output, uncertainty, row) in enumerate(zip(full_outputs, full_uncertainties, surface_reports)):
            stage_diag = row.get("joint_surface_refinement", {})
            if stage_diag.get("applied"):
                _record_champion_candidate(
                    index, "joint_multisurface", output, uncertainty,
                    stage_diag.get("refined_validation", row.get("validation")),
                    float(stage_diag.get("refined_worst_fold_normalized_p80", row.get("worst_sector_normalized_p80", 0.0))),
                    champion_outputs, champion_uncertainties, champion_metrics, champion_worst,
                    champion_stage, champion_history,
                )
        full_outputs, full_uncertainties = _restore_champion_state(
            champion_outputs, champion_uncertainties, champion_metrics, champion_worst, surface_reports
        )
        _log(f"Совместная модель завершена; applied={joint_diagnostics.get('applied')}", log)
    else:
        for row in surface_reports:
            row["joint_surface_refinement"] = {"applied": False, "reason": joint_diagnostics.get("reason")}
    step += 1
    _progress(step, total_steps, "Совместное уточнение поверхностей", progress)

    target_aware_diagnostics: dict[str, Any] = {"applied": False, "reason": "Target-aware уточнение отключено"}
    if settings.target_aware_refinement_enabled and len(project.surfaces) >= 2 and project.features:
        _log("Target-aware этап: AOA, адаптация к неизвестной области, multiscale SVC и guided graph", log)
        selected_for_target = list(joint_diagnostics.get("selected_feature_indices", []))
        target_result = target_aware_refine_surfaces(
            [surface.values for surface in project.surfaces],
            [surface.known for surface in project.surfaces],
            full_outputs,
            [feature.values for feature in project.features],
            [feature.title for feature in project.features],
            [surface.robust_scale for surface in project.surfaces],
            [surface.title for surface in project.surfaces],
            selected_feature_indices=selected_for_target,
            seed=settings.random_seed + 11003,
            max_dim=settings.target_aware_refinement_max_dim,
            max_features=settings.target_aware_refinement_max_features,
            max_rows_per_fold=settings.target_aware_refinement_rows_per_fold,
        )
        target_aware_diagnostics = target_result.diagnostics
        target_rows = list(target_aware_diagnostics.get("surfaces", []))
        if target_aware_diagnostics.get("applied"):
            updated_outputs: list[np.ndarray] = []
            for index, (surface, before, after, uncertainty, row) in enumerate(zip(
                project.surfaces, full_outputs, target_result.values, full_uncertainties, surface_reports
            )):
                surface_diag = target_rows[index] if index < len(target_rows) else {"applied": False}
                row["target_aware_refinement"] = surface_diag
                if surface_diag.get("applied"):
                    delta = np.abs(after - before).astype(np.float32)
                    unknown = ~surface.known
                    validation = dict(surface_diag.get("refined_validation", {}))
                    row["validation_before_target_aware"] = row.get("validation")
                    if validation:
                        row["validation"] = validation
                        row["final_validation_estimate"] = validation
                        worst = float(surface_diag.get("refined_worst_fold_normalized_p80", row.get("worst_sector_normalized_p80", 0.0)))
                        row["worst_sector_normalized_p80"] = worst
                        try:
                            metric_object = Metrics(
                                int(validation.get("n", 0)), float(validation.get("mae", 0.0)),
                                float(validation.get("p80", 0.0)), float(validation.get("p95", 0.0)),
                                float(validation.get("rmse", 0.0)), float(validation.get("bias", 0.0)),
                                float(validation.get("r2", 0.0)), float(validation.get("normalized_mae", 0.0)),
                                float(validation.get("normalized_p80", 0.0)), float(validation.get("normalized_p95", 0.0)),
                                float(validation.get("score", 0.0)),
                            )
                            row["quality"] = _quality_label(metric_object, worst)
                        except Exception:
                            pass
                    p80_floor = float(validation.get("p80", row.get("validation", {}).get("p80", 0.0)))
                    p95_floor = float(validation.get("p95", max(p80_floor, 0.0)))
                    aoa_rel = float(surface_diag.get("aoa_target_median_reliability", target_aware_diagnostics.get("aoa", {}).get("target_median_reliability", 1.0)))
                    distance = distance_transform_edt(unknown).astype(np.float32)
                    d80 = float(np.percentile(distance[unknown], 80)) if np.any(unknown) else 1.0
                    floor = np.full(after.shape, p80_floor, dtype=np.float32)
                    floor[distance > d80] = max(p80_floor, 0.70 * p95_floor)
                    uncertainty[unknown] = np.maximum(
                        uncertainty[unknown],
                        floor[unknown] + 0.28 * delta[unknown] + (1.0 - aoa_rel) * 0.18 * p95_floor,
                    )
                relaxed = _boundary_relaxation(surface.values, surface.known, after, width=5)
                relaxed[surface.known] = surface.values[surface.known]
                updated_outputs.append(relaxed.astype(np.float32))
            full_outputs = updated_outputs
        else:
            for index, row in enumerate(surface_reports):
                row["target_aware_refinement"] = target_rows[index] if index < len(target_rows) else {
                    "applied": False, "reason": target_aware_diagnostics.get("reason", "Target-aware модель не принята")
                }
        for index, (output, uncertainty, row) in enumerate(zip(full_outputs, full_uncertainties, surface_reports)):
            stage_diag = row.get("target_aware_refinement", {})
            if stage_diag.get("applied"):
                _record_champion_candidate(
                    index, "target_aware", output, uncertainty,
                    stage_diag.get("refined_validation", row.get("validation")),
                    float(stage_diag.get("refined_worst_fold_normalized_p80", row.get("worst_sector_normalized_p80", 0.0))),
                    champion_outputs, champion_uncertainties, champion_metrics, champion_worst,
                    champion_stage, champion_history,
                )
        full_outputs, full_uncertainties = _restore_champion_state(
            champion_outputs, champion_uncertainties, champion_metrics, champion_worst, surface_reports
        )
        _log(f"Target-aware этап завершён; applied={target_aware_diagnostics.get('applied')}", log)
    else:
        for row in surface_reports:
            row["target_aware_refinement"] = {"applied": False, "reason": target_aware_diagnostics.get("reason")}
    step += 1
    _progress(step, total_steps, "Target-aware уточнение неизвестной области", progress)

    full_stack_diagnostics: dict[str, Any] = {"applied": False, "reason": "Full-stack уточнение отключено"}
    if settings.full_stack_refinement_enabled and project.features:
        _log("Full-stack этап: per-surface признаки, analog/RFF эксперты, nested spatial Super Learner и native detail transfer", log)
        preferred_for_stack = list(target_aware_diagnostics.get("selected_feature_indices", []))
        if not preferred_for_stack:
            preferred_for_stack = list(joint_diagnostics.get("selected_feature_indices", []))
        stack_result = full_stack_refine_surfaces(
            [surface.values for surface in project.surfaces],
            [surface.known for surface in project.surfaces],
            full_outputs,
            [feature.values for feature in project.features],
            [feature.title for feature in project.features],
            [surface.robust_scale for surface in project.surfaces],
            [surface.title for surface in project.surfaces],
            preferred_feature_indices=preferred_for_stack,
            seed=settings.random_seed + 17011,
            max_dim=settings.full_stack_refinement_max_dim,
            max_features_per_surface=settings.full_stack_max_features_per_surface,
            max_rows_per_fold=settings.full_stack_rows_per_fold,
            native_detail=settings.full_stack_native_detail,
            log_callback=lambda message: _log(message, log),
        )
        full_stack_diagnostics = stack_result.diagnostics
        stack_rows = list(full_stack_diagnostics.get("surfaces", []))
        if full_stack_diagnostics.get("applied"):
            updated_outputs: list[np.ndarray] = []
            for index, (surface, before, after, uncertainty, row) in enumerate(zip(
                project.surfaces, full_outputs, stack_result.values, full_uncertainties, surface_reports
            )):
                surface_diag = stack_rows[index] if index < len(stack_rows) else {"applied": False}
                row["full_stack_refinement"] = surface_diag
                if surface_diag.get("applied"):
                    delta = np.abs(after - before).astype(np.float32)
                    unknown = ~surface.known
                    validation = dict(surface_diag.get("refined_validation", {}))
                    row["validation_before_full_stack"] = row.get("validation")
                    if validation:
                        row["validation"] = validation
                        row["final_validation_estimate"] = validation
                        worst = float(surface_diag.get("refined_worst_fold_normalized_p80", row.get("worst_sector_normalized_p80", 0.0)))
                        row["worst_sector_normalized_p80"] = worst
                        try:
                            metric_object = Metrics(
                                int(validation.get("n", 0)), float(validation.get("mae", 0.0)),
                                float(validation.get("p80", 0.0)), float(validation.get("p95", 0.0)),
                                float(validation.get("rmse", 0.0)), float(validation.get("bias", 0.0)),
                                float(validation.get("r2", 0.0)), float(validation.get("normalized_mae", 0.0)),
                                float(validation.get("normalized_p80", 0.0)), float(validation.get("normalized_p95", 0.0)),
                                float(validation.get("score", 0.0)),
                            )
                            row["quality"] = _quality_label(metric_object, worst)
                        except Exception:
                            pass
                    p80_floor = float(validation.get("p80", row.get("validation", {}).get("p80", 0.0)))
                    p95_floor = float(validation.get("p95", max(p80_floor, 0.0)))
                    distance = distance_transform_edt(unknown).astype(np.float32)
                    d80 = float(np.percentile(distance[unknown], 80)) if np.any(unknown) else 1.0
                    floor = np.full(after.shape, p80_floor, dtype=np.float32)
                    floor[distance > d80] = max(p80_floor, 0.72 * p95_floor)
                    uncertainty[unknown] = np.maximum(uncertainty[unknown], floor[unknown] + 0.25 * delta[unknown])
                relaxed = _boundary_relaxation(surface.values, surface.known, after, width=4)
                relaxed[surface.known] = surface.values[surface.known]
                updated_outputs.append(relaxed.astype(np.float32))
            full_outputs = updated_outputs
        else:
            for index, row in enumerate(surface_reports):
                row["full_stack_refinement"] = stack_rows[index] if index < len(stack_rows) else {
                    "applied": False, "reason": full_stack_diagnostics.get("reason", "Full-stack модель не принята")
                }
        for index, (output, uncertainty, row) in enumerate(zip(full_outputs, full_uncertainties, surface_reports)):
            stage_diag = row.get("full_stack_refinement", {})
            if stage_diag.get("applied"):
                _record_champion_candidate(
                    index, "full_stack", output, uncertainty,
                    stage_diag.get("refined_validation", row.get("validation")),
                    float(stage_diag.get("refined_worst_fold_normalized_p80", row.get("worst_sector_normalized_p80", 0.0))),
                    champion_outputs, champion_uncertainties, champion_metrics, champion_worst,
                    champion_stage, champion_history,
                )
        _log(f"Full-stack этап завершён; applied={full_stack_diagnostics.get('applied')}", log)
    else:
        for row in surface_reports:
            row["full_stack_refinement"] = {"applied": False, "reason": full_stack_diagnostics.get("reason")}
    step += 1
    _progress(step, total_steps, "Full-stack пространственный Super Learner", progress)


    full_outputs = [array.copy() for array in champion_outputs]
    full_uncertainties = [array.copy() for array in champion_uncertainties]

    native_boundary_diagnostics: dict[str, Any] = {"applied": False, "reason": "Native boundary refinement disabled"}
    if settings.native_boundary_refinement_enabled and project.features:
        _log("Native boundary: target-shaped folds and scale-consistent 100 m refinement", log)
        preferred_native: list[list[int]] = []
        for row in surface_reports:
            preferred = list(row.get("full_stack_refinement", {}).get("selected_feature_indices", []))
            if not preferred:
                preferred = list(row.get("joint_surface_refinement", {}).get("selected_feature_indices", []))
            if not preferred:
                preferred = list(row.get("masked_extrapolation_refinement", {}).get("selected_feature_indices", []))
            preferred_native.append(preferred)
        native_result = native_boundary_refine_surfaces(
            [surface.values for surface in project.surfaces],
            [surface.known for surface in project.surfaces],
            [array.copy() for array in champion_outputs],
            [feature.values for feature in project.features],
            [feature.title for feature in project.features],
            [surface.robust_scale for surface in project.surfaces],
            [surface.title for surface in project.surfaces],
            preferred_feature_rows=preferred_native,
            seed=settings.random_seed + 23011,
            max_dim=settings.native_boundary_max_dim,
            max_features=settings.native_boundary_max_features,
            rows_per_fold=settings.native_boundary_rows_per_fold,
            log_callback=lambda message: _log(message, log),
        )
        native_boundary_diagnostics = native_result.diagnostics
        native_rows = list(native_boundary_diagnostics.get("surfaces", []))
        for index, (surface, candidate, row) in enumerate(zip(project.surfaces, native_result.values, surface_reports)):
            diag = dict(native_rows[index] if index < len(native_rows) else {"applied": False})
            row["native_boundary_refinement"] = diag
            if not diag.get("applied"):
                continue
            candidate_array = np.asarray(candidate, dtype=np.float32).copy()
            candidate_array[surface.known] = surface.values[surface.known]
            candidate_uncertainty = np.asarray(champion_uncertainties[index], dtype=np.float32).copy()
            delta = np.abs(candidate_array - champion_outputs[index]).astype(np.float32)
            unknown = ~surface.known
            metric, worst = _project_same_fold_improvement(
                champion_metrics[index], champion_worst[index],
                diag.get("base_validation", champion_metrics[index]),
                diag.get("refined_validation", champion_metrics[index]),
                float(diag.get("base_worst_fold_normalized_p80", champion_worst[index])),
                float(diag.get("refined_worst_fold_normalized_p80", champion_worst[index])),
            )
            diag["projected_champion_validation"] = metric
            diag["projected_champion_worst_fold_normalized_p80"] = float(worst)
            diag["comparison_policy"] = "same-fold champion surrogate ratios projected onto locked champion metrics"
            if np.any(unknown):
                candidate_uncertainty[unknown] = np.maximum(
                    candidate_uncertainty[unknown],
                    np.float32(metric.get("p80", 0.0)) + np.float32(0.24) * delta[unknown],
                )
            _record_champion_candidate(
                index, "native_boundary_100m", candidate_array, candidate_uncertainty,
                metric, worst, champion_outputs, champion_uncertainties, champion_metrics,
                champion_worst, champion_stage, champion_history,
            )
    else:
        for row in surface_reports:
            row["native_boundary_refinement"] = {"applied": False, "reason": native_boundary_diagnostics.get("reason")}

    full_outputs, full_uncertainties = _restore_champion_state(
        champion_outputs, champion_uncertainties, champion_metrics, champion_worst, surface_reports
    )
    step += 1
    _progress(step, total_steps, "Native boundary refinement on 100 m grid", progress)


    sector_crossfit_diagnostics: dict[str, Any] = {"applied": False, "reason": "Sector cross-fit disabled"}
    if settings.sector_crossfit_enabled and project.features:
        target_indices: list[int] = []
        for index, metric_row in enumerate(champion_metrics):
            m = _complete_metric_row(metric_row)
            metric_object = Metrics(
                int(m.get("n", 0)), float(m.get("mae", 0.0)),
                float(m.get("p80", 0.0)), float(m.get("p95", 0.0)),
                float(m.get("rmse", 0.0)), float(m.get("bias", 0.0)),
                float(m.get("r2", 0.0)), float(m.get("normalized_mae", 0.0)),
                float(m.get("normalized_p80", 0.0)), float(m.get("normalized_p95", 0.0)),
                float(m.get("score", 0.0)),
            )
            if _quality_label(metric_object, champion_worst[index]) == "Требует проверки":
                target_indices.append(index)
        if target_indices:
            _log(
                "Safe high-confidence shadow search: all-sector leave-one-gap-out, "
                "directional routing and fold-safe horizon context",
                log,
            )
            preferred_sector: list[list[int]] = []
            for row in surface_reports:
                preferred = list(row.get("native_boundary_refinement", {}).get("selected_feature_indices", []))
                if not preferred:
                    preferred = list(row.get("full_stack_refinement", {}).get("selected_feature_indices", []))
                if not preferred:
                    preferred = list(row.get("joint_surface_refinement", {}).get("selected_feature_indices", []))
                preferred_sector.append(preferred)
            sector_result = sector_crossfit_refine_surfaces(
                [surface.values for surface in project.surfaces],
                [surface.known for surface in project.surfaces],
                [array.copy() for array in champion_outputs],
                [feature.values for feature in project.features],
                [feature.title for feature in project.features],
                [surface.robust_scale for surface in project.surfaces],
                [surface.title for surface in project.surfaces],
                preferred_feature_rows=preferred_sector,
                seed=settings.random_seed + 27017,
                max_features=settings.sector_crossfit_max_features,
                rows_per_fold=settings.sector_crossfit_rows_per_fold,
                target_indices=target_indices,
                log_callback=lambda message: _log(message, log),
            )
            sector_crossfit_diagnostics = sector_result.diagnostics
            sector_rows = list(sector_crossfit_diagnostics.get("surfaces", []))
            for index, (surface, candidate, row) in enumerate(zip(
                project.surfaces, sector_result.values, surface_reports
            )):
                diag = dict(sector_rows[index] if index < len(sector_rows) else {"applied": False})
                row["sector_crossfit_refinement"] = diag
                if not diag.get("applied"):
                    continue
                candidate_array = np.asarray(candidate, dtype=np.float32).copy()
                candidate_array[surface.known] = surface.values[surface.known]
                candidate_uncertainty = np.asarray(champion_uncertainties[index], dtype=np.float32).copy()
                delta = np.abs(candidate_array - champion_outputs[index]).astype(np.float32)
                unknown = ~surface.known
                metric, worst = _project_same_fold_improvement(
                    champion_metrics[index], champion_worst[index],
                    diag.get("base_validation", champion_metrics[index]),
                    diag.get("refined_validation", champion_metrics[index]),
                    float(diag.get("base_worst_fold_normalized_p80", champion_worst[index])),
                    float(diag.get("refined_worst_fold_normalized_p80", champion_worst[index])),
                )
                diag["projected_champion_validation"] = metric
                diag["projected_champion_worst_fold_normalized_p80"] = float(worst)
                diag["comparison_policy"] = "same-fold sector leave-one-gap-out ratios projected onto current-run champion"
                if np.any(unknown):
                    candidate_uncertainty[unknown] = np.maximum(
                        candidate_uncertainty[unknown],
                        np.float32(metric.get("p80", 0.0)) + np.float32(0.22) * delta[unknown],
                    )
                _record_champion_candidate(
                    index, "sector_crossfit_native100m", candidate_array, candidate_uncertainty,
                    metric, worst, champion_outputs, champion_uncertainties, champion_metrics,
                    champion_worst, champion_stage, champion_history,
                )
                accepted = str(champion_stage[index]).startswith("sector_crossfit_native100m")
                diag["champion_gate_passed"] = bool(accepted)
                if not accepted:
                    diag["applied"] = False
                    diag["reason"] = (
                        "Sector cross-fit improved its own leave-one-gap-out benchmark, "
                        "but the current-run champion gate rejected the projected candidate."
                    )
        else:
            sector_crossfit_diagnostics = {
                "applied": False,
                "reason": "All surfaces already meet the working-quality threshold",
                "surfaces": [
                    {"surface": surface.title, "applied": False, "reason": "Already working"}
                    for surface in project.surfaces
                ],
            }
            for row in surface_reports:
                row["sector_crossfit_refinement"] = {"applied": False, "reason": "Already working"}
    else:
        for row in surface_reports:
            row["sector_crossfit_refinement"] = {"applied": False, "reason": sector_crossfit_diagnostics.get("reason")}

    full_outputs, full_uncertainties = _restore_champion_state(
        champion_outputs, champion_uncertainties, champion_metrics, champion_worst, surface_reports
    )
    step += 1
    _progress(step, total_steps, "Sector-aware cross-fit refinement", progress)


    interval_thickness_diagnostics: dict[str, Any] = {"applied": False, "reason": "Interval thickness refinement disabled"}
    if settings.interval_thickness_refinement_enabled and project.features and len(project.surfaces) >= 3:
        target_indices: list[int] = []
        _, preliminary_stratigraphy = _project_stratigraphy(
            champion_outputs, project.surfaces, False)
        preliminary_topology = _assess_stage1_topology(
            champion_outputs, project.surfaces, preliminary_stratigraphy.get("relations", []))
        for index, metric_row in enumerate(champion_metrics):
            m = _complete_metric_row(metric_row)
            metric_object = Metrics(
                int(m.get("n", 0)), float(m.get("mae", 0.0)),
                float(m.get("p80", 0.0)), float(m.get("p95", 0.0)),
                float(m.get("rmse", 0.0)), float(m.get("bias", 0.0)),
                float(m.get("r2", 0.0)), float(m.get("normalized_mae", 0.0)),
                float(m.get("normalized_p80", 0.0)), float(m.get("normalized_p95", 0.0)),
                float(m.get("score", 0.0)),
            )
            if _quality_label(metric_object, champion_worst[index]) == "Требует проверки":
                target_indices.append(index)
        if not preliminary_topology["passed"]:
            for relation in preliminary_stratigraphy.get("relations", []):
                if not relation.get("active"):
                    continue
                row = next((r for r in preliminary_topology["intervals"]
                            if r["upper"] == relation["upper"] and r["lower"] == relation["lower"]), None)
                if row and row["crossing_fraction"] > .02:
                    target_indices.extend((relation["upper_index"], relation["lower_index"]))
            target_indices = sorted(set(target_indices))
            _log(f"Stage 1 topology rescue: {100*preliminary_topology['crossing_fraction']:.2f}% "
                 f"crossings; interval candidates for {len(target_indices)} horizons", log)
        if target_indices:
            _log(
                "Safe high-confidence interval search: dual adjacent-horizon consensus, "
                "target-shaped cross-fit and convex sector routing",
                log,
            )
            preferred_interval: list[list[int]] = []
            for row in surface_reports:
                preferred = list(row.get("sector_crossfit_refinement", {}).get("selected_feature_indices", []))
                if not preferred:
                    preferred = list(row.get("native_boundary_refinement", {}).get("selected_feature_indices", []))
                if not preferred:
                    preferred = list(row.get("full_stack_refinement", {}).get("selected_feature_indices", []))
                preferred_interval.append(preferred)
            interval_result = interval_thickness_refine_surfaces(
                [surface.values for surface in project.surfaces],
                [surface.known for surface in project.surfaces],
                [array.copy() for array in champion_outputs],
                [feature.values for feature in project.features],
                [feature.title for feature in project.features],
                [surface.robust_scale for surface in project.surfaces],
                [surface.title for surface in project.surfaces],
                preferred_feature_rows=preferred_interval,
                target_indices=target_indices,
                seed=settings.random_seed + 31013,
                max_features=settings.interval_thickness_max_features,
                rows_per_fold=settings.interval_thickness_rows_per_fold,
                log_callback=lambda message: _log(message, log),
            )
            interval_thickness_diagnostics = interval_result.diagnostics
            interval_thickness_diagnostics["topology_rescue_requested"] = not preliminary_topology["passed"]
            interval_thickness_diagnostics["preliminary_topology"] = preliminary_topology
            interval_rows = list(interval_thickness_diagnostics.get("surfaces", []))
            for index, (surface, candidate, row) in enumerate(zip(project.surfaces, interval_result.values, surface_reports)):
                diag = dict(interval_rows[index] if index < len(interval_rows) else {"applied": False})
                row["interval_thickness_refinement"] = diag
                if not diag.get("applied"):
                    continue
                candidate_array = np.asarray(candidate, dtype=np.float32).copy()
                candidate_array[surface.known] = surface.values[surface.known]
                candidate_uncertainty = np.asarray(champion_uncertainties[index], dtype=np.float32).copy()
                delta = np.abs(candidate_array - champion_outputs[index]).astype(np.float32)
                unknown = ~surface.known
                metric, worst = _project_same_fold_improvement(
                    champion_metrics[index], champion_worst[index],
                    diag.get("base_validation", champion_metrics[index]),
                    diag.get("refined_validation", champion_metrics[index]),
                    float(diag.get("base_worst_fold_normalized_p80", champion_worst[index])),
                    float(diag.get("refined_worst_fold_normalized_p80", champion_worst[index])),
                )
                diag["projected_champion_validation"] = metric
                diag["projected_champion_worst_fold_normalized_p80"] = float(worst)
                diag["comparison_policy"] = "same-fold dual interval-thickness ratios projected onto current-run champion"
                if np.any(unknown):
                    candidate_uncertainty[unknown] = np.maximum(
                        candidate_uncertainty[unknown],
                        np.float32(metric.get("p80", 0.0)) + np.float32(0.18) * delta[unknown],
                    )
                _record_champion_candidate(
                    index, "interval_thickness_consensus", candidate_array, candidate_uncertainty,
                    metric, worst, champion_outputs, champion_uncertainties, champion_metrics,
                    champion_worst, champion_stage, champion_history,
                )
                accepted = str(champion_stage[index]).startswith("interval_thickness_consensus")
                diag["champion_gate_passed"] = bool(accepted)
                if not accepted:
                    diag["applied"] = False
                    diag["reason"] = (
                        "Interval-thickness consensus improved its own target-shaped benchmark, "
                        "but the current-run champion gate rejected the projected candidate."
                    )
        else:
            interval_thickness_diagnostics = {
                "applied": False,
                "reason": "All surfaces already meet the working-quality threshold",
                "surfaces": [
                    {"surface": surface.title, "applied": False, "reason": "Already working"}
                    for surface in project.surfaces
                ],
            }
            for row in surface_reports:
                row["interval_thickness_refinement"] = {"applied": False, "reason": "Already working"}
    else:
        for row in surface_reports:
            row["interval_thickness_refinement"] = {"applied": False, "reason": interval_thickness_diagnostics.get("reason")}

    full_outputs, full_uncertainties = _restore_champion_state(
        champion_outputs, champion_uncertainties, champion_metrics, champion_worst, surface_reports
    )
    step += 1
    _progress(step, total_steps, "Dual interval-thickness consensus", progress)


    high_confidence_portfolio: dict[str, Any] = {
        "applied": False,
        "method": "deterministic_single_run_portfolio_over_frozen_in_run_champion",
        "trials": [],
    }
    shadow_targets = [
        index for index, metric in enumerate(champion_metrics)
        if _quality_rank(metric, champion_worst[index]) < 2
    ]
    if settings.high_confidence_portfolio_enabled and shadow_targets and project.features:
        shadow_base_outputs = [array.copy() for array in champion_outputs]
        shadow_base_metrics = [_complete_metric_row(metric) for metric in champion_metrics]
        shadow_base_worst = [float(value) for value in champion_worst]
        shadow_base_uncertainties = [array.copy() for array in champion_uncertainties]
        preferred_shadow: list[list[int]] = []
        for row in surface_reports:
            preferred = list(row.get("sector_crossfit_refinement", {}).get("selected_feature_indices", []))
            if not preferred:
                preferred = list(row.get("native_boundary_refinement", {}).get("selected_feature_indices", []))
            if not preferred:
                preferred = list(row.get("full_stack_refinement", {}).get("selected_feature_indices", []))
            preferred_shadow.append(preferred)
        for row in surface_reports:
            row["high_confidence_shadow_portfolio"] = {
                "eligible": row["title"] in {project.surfaces[i].title for i in shadow_targets},
                "in_run_champion_frozen": True,
                "trials": [],
            }

        portfolio_specs: list[tuple[str, str, int]] = [
            ("shadow_high_sector_seed_a", "high_sector", settings.random_seed + 47017),
            ("shadow_high_sector_seed_b", "high_sector", settings.random_seed + 57017),
            ("shadow_stable_hard_sector", "stable_sector", settings.random_seed + 67017),
            ("shadow_high_interval", "high_interval", settings.random_seed + 71013),
        ]
        for trial_name, kind, trial_seed in portfolio_specs:
            _check_cancel(cancel_flag)
            _log(f"High-confidence shadow portfolio: {trial_name}", log)
            if kind == "high_sector":
                trial_result = high_confidence_sector_refine_surfaces(
                    [surface.values for surface in project.surfaces],
                    [surface.known for surface in project.surfaces],
                    [array.copy() for array in shadow_base_outputs],
                    [feature.values for feature in project.features],
                    [feature.title for feature in project.features],
                    [surface.robust_scale for surface in project.surfaces],
                    [surface.title for surface in project.surfaces],
                    preferred_feature_rows=preferred_shadow,
                    seed=trial_seed,
                    max_features=settings.sector_crossfit_max_features,
                    rows_per_fold=settings.sector_crossfit_rows_per_fold,
                    target_indices=shadow_targets,
                    log_callback=lambda message: _log(message, log),
                )
            elif kind == "stable_sector":
                trial_result = sector_crossfit_refine_surfaces(
                    [surface.values for surface in project.surfaces],
                    [surface.known for surface in project.surfaces],
                    [array.copy() for array in shadow_base_outputs],
                    [feature.values for feature in project.features],
                    [feature.title for feature in project.features],
                    [surface.robust_scale for surface in project.surfaces],
                    [surface.title for surface in project.surfaces],
                    preferred_feature_rows=preferred_shadow,
                    seed=trial_seed,
                    max_features=settings.sector_crossfit_max_features,
                    rows_per_fold=settings.sector_crossfit_rows_per_fold,
                    target_indices=shadow_targets,
                    log_callback=lambda message: _log(message, log),
                )
            else:
                trial_result = high_confidence_interval_refine_surfaces(
                    [surface.values for surface in project.surfaces],
                    [surface.known for surface in project.surfaces],
                    [array.copy() for array in shadow_base_outputs],
                    [feature.values for feature in project.features],
                    [feature.title for feature in project.features],
                    [surface.robust_scale for surface in project.surfaces],
                    [surface.title for surface in project.surfaces],
                    preferred_feature_rows=preferred_shadow,
                    target_indices=shadow_targets,
                    seed=trial_seed,
                    max_features=settings.interval_thickness_max_features,
                    rows_per_fold=settings.interval_thickness_rows_per_fold,
                    log_callback=lambda message: _log(message, log),
                )
            trial_rows = list(trial_result.diagnostics.get("surfaces", []))
            accepted_count = 0
            trial_summary: list[dict[str, Any]] = []
            for index, (surface, candidate) in enumerate(zip(project.surfaces, trial_result.values)):
                diag = dict(trial_rows[index] if index < len(trial_rows) else {"applied": False})
                entry: dict[str, Any] = {
                    "surface": surface.title,
                    "trial": trial_name,
                    "internal_applied": bool(diag.get("applied")),
                    "champion_before_stage": champion_stage[index],
                }
                if index not in shadow_targets or not diag.get("applied"):
                    entry["accepted"] = False
                    entry["reason"] = diag.get("reason", "not eligible or internal benchmark rejected")
                    surface_reports[index]["high_confidence_shadow_portfolio"]["trials"].append(entry)
                    trial_summary.append(entry)
                    continue
                candidate_array = np.asarray(candidate, dtype=np.float32).copy()
                candidate_array[surface.known] = surface.values[surface.known]
                metric, worst = _project_same_fold_improvement(
                    shadow_base_metrics[index], shadow_base_worst[index],
                    diag.get("base_validation", shadow_base_metrics[index]),
                    diag.get("refined_validation", shadow_base_metrics[index]),
                    float(diag.get("base_worst_fold_normalized_p80", shadow_base_worst[index])),
                    float(diag.get("refined_worst_fold_normalized_p80", shadow_base_worst[index])),
                )
                candidate_uncertainty = np.asarray(shadow_base_uncertainties[index], dtype=np.float32).copy()
                delta = np.abs(candidate_array - shadow_base_outputs[index]).astype(np.float32)
                unknown = ~surface.known
                if np.any(unknown):
                    candidate_uncertainty[unknown] = np.maximum(
                        candidate_uncertainty[unknown],
                        np.float32(metric.get("p80", 0.0)) + np.float32(0.20) * delta[unknown],
                    )
                stage_name = f"{trial_name}"
                before_stage = champion_stage[index]
                before_risk = _champion_risk(champion_metrics[index], champion_worst[index])
                _record_champion_candidate(
                    index, stage_name, candidate_array, candidate_uncertainty,
                    metric, worst, champion_outputs, champion_uncertainties,
                    champion_metrics, champion_worst, champion_stage, champion_history,
                )
                accepted = champion_stage[index] != before_stage and str(champion_stage[index]).startswith(stage_name)
                if accepted:
                    accepted_count += 1
                entry.update({
                    "accepted": bool(accepted),
                    "projected_validation": metric,
                    "projected_worst_fold_normalized_p80": float(worst),
                    "champion_after_stage": champion_stage[index],
                    "risk_before": float(before_risk),
                    "risk_after": float(_champion_risk(champion_metrics[index], champion_worst[index])),
                    "quality_before": int(_quality_rank(shadow_base_metrics[index], shadow_base_worst[index])),
                    "quality_after": int(_quality_rank(champion_metrics[index], champion_worst[index])),
                })
                surface_reports[index]["high_confidence_shadow_portfolio"]["trials"].append(entry)
                trial_summary.append(entry)
            high_confidence_portfolio["trials"].append({
                "name": trial_name,
                "kind": kind,
                "seed": int(trial_seed),
                "accepted_surfaces": int(accepted_count),
                "surfaces": trial_summary,
            })
        high_confidence_portfolio["applied"] = bool(any(
            trial.get("accepted_surfaces", 0) > 0 for trial in high_confidence_portfolio["trials"]
        ))
        full_outputs, full_uncertainties = _restore_champion_state(
            champion_outputs, champion_uncertainties, champion_metrics, champion_worst, surface_reports
        )
    else:
        for row in surface_reports:
            row["high_confidence_shadow_portfolio"] = {
                "eligible": False,
                "in_run_champion_frozen": True,
                "trials": [],
                "reason": "All surfaces already High or no transformants",
            }
    step += 1
    _progress(step, total_steps, "Однопроходный детерминированный портфель кандидатов", progress)

    for index, row in enumerate(surface_reports):
        row["champion_registry"] = {
            "selected_stage": champion_stage[index],
            "selected_validation": champion_metrics[index],
            "selected_worst_fold_normalized_p80": float(champion_worst[index]),
            "history": champion_history[index],
            "later_stages_cannot_overwrite_without_improvement": True,
            "quality_class_monotonic": True,
            "high_confidence_search_is_single_run_portfolio": True,
        }
        row["validation"] = champion_metrics[index]
        row["final_validation_estimate"] = champion_metrics[index]
        row["worst_sector_normalized_p80"] = float(champion_worst[index])
        try:
            m = champion_metrics[index]
            metric_object = Metrics(
                int(m.get("n", 0)), float(m.get("mae", 0.0)),
                float(m.get("p80", 0.0)), float(m.get("p95", 0.0)),
                float(m.get("rmse", 0.0)), float(m.get("bias", 0.0)),
                float(m.get("r2", 0.0)), float(m.get("normalized_mae", 0.0)),
                float(m.get("normalized_p80", 0.0)), float(m.get("normalized_p95", 0.0)),
                float(m.get("score", 0.0)),
            )
            row["quality"] = _quality_label(metric_object, champion_worst[index])
        except Exception:
            pass

    integrated_diagnostics: dict[str, Any] = {"applied": False, "reason": "Единый финализатор отключён"}
    if settings.integrated_finalizer_enabled and project.features:
        _log("Финальный locked benchmark: кандидат проверяется жёстким export-guard", log)
        preferred_rows: list[list[int]] = []
        for row in surface_reports:
            preferred = list(row.get("full_stack_refinement", {}).get("selected_feature_indices", []))
            if not preferred:
                preferred = list(row.get("masked_extrapolation_refinement", {}).get("selected_feature_indices", []))
            preferred_rows.append(preferred)
        integrated_result = integrated_finalize_surfaces(
            [surface.values for surface in project.surfaces],
            [surface.known for surface in project.surfaces],
            [array.copy() for array in champion_outputs],
            [feature.values for feature in project.features],
            [feature.title for feature in project.features],
            [surface.robust_scale for surface in project.surfaces],
            [surface.title for surface in project.surfaces],
            preferred_feature_rows=preferred_rows,
            seed=settings.random_seed + 31001,
            max_dim=settings.integrated_finalizer_max_dim,
            max_features_per_surface=settings.integrated_finalizer_max_features,
            max_rows_per_fold=settings.integrated_finalizer_rows_per_fold,
            log_callback=lambda message: _log(message, log),
        )
        integrated_diagnostics = integrated_result.diagnostics
        integrated_rows = list(integrated_diagnostics.get("surfaces", []))
        for index, (surface, candidate, row) in enumerate(zip(
            project.surfaces, integrated_result.values, surface_reports
        )):
            diag = dict(integrated_rows[index] if index < len(integrated_rows) else {"applied": False})
            row["integrated_final_refinement"] = diag
            before_metric = _complete_metric_row(champion_metrics[index])
            before_worst = float(champion_worst[index])
            before_stage = str(champion_stage[index])
            candidate_metric = _complete_metric_row(diag.get("refined_validation"), before_metric)
            candidate_worst = float(diag.get("refined_worst_fold_normalized_p80", before_worst))


            if diag.get("applied"):
                candidate_array = np.asarray(candidate, dtype=np.float32).copy()
                candidate_array[surface.known] = surface.values[surface.known]
                candidate_uncertainty = np.asarray(champion_uncertainties[index], dtype=np.float32).copy()
                delta = np.abs(candidate_array - champion_outputs[index]).astype(np.float32)
                unknown = ~surface.known
                if np.any(unknown):
                    candidate_uncertainty[unknown] = np.maximum(
                        candidate_uncertainty[unknown],
                        np.float32(candidate_metric.get("p80", 0.0)) + np.float32(0.28) * delta[unknown],
                    )
                _record_champion_candidate(
                    index, "integrated_locked_final", candidate_array, candidate_uncertainty,
                    candidate_metric, candidate_worst,
                    champion_outputs, champion_uncertainties, champion_metrics, champion_worst,
                    champion_stage, champion_history,
                )

            accepted = str(champion_stage[index]).startswith("integrated_locked_final")
            diag["internal_locked_gate_passed"] = bool(diag.get("applied"))
            diag["export_champion_gate_passed"] = bool(accepted)
            diag["champion_before_stage"] = before_stage
            diag["champion_before_validation"] = before_metric
            diag["candidate_validation"] = candidate_metric
            diag["candidate_worst_fold_normalized_p80"] = candidate_worst
            if not accepted:
                diag["applied"] = False
                if diag.get("internal_locked_gate_passed"):
                    diag["reason"] = (
                        "Кандидат прошёл внутренний fold, но отклонён жёстким export-guard: "
                        "он не лучше текущего champion по P80/P95/R²/худшему fold."
                    )
                else:
                    diag.setdefault("reason", "Внутренний locked benchmark не подтвердил улучшение")
            row["integrated_final_refinement"] = diag


        full_outputs = [np.asarray(array, dtype=np.float32).copy() for array in champion_outputs]
        full_uncertainties = [np.asarray(array, dtype=np.float32).copy() for array in champion_uncertainties]
    else:
        for row in surface_reports:
            row["integrated_final_refinement"] = {"applied": False, "reason": integrated_diagnostics.get("reason")}


    for index, row in enumerate(surface_reports):
        row["champion_registry"] = {
            "selected_stage": champion_stage[index],
            "selected_validation": champion_metrics[index],
            "selected_worst_fold_normalized_p80": float(champion_worst[index]),
            "history": champion_history[index],
            "later_stages_cannot_overwrite_without_improvement": True,
            "quality_class_monotonic": True,
            "high_confidence_search_is_single_run_portfolio": True,
            "hard_export_guard": True,
            "final_stage": champion_stage[index],
        }
        row["validation"] = champion_metrics[index]
        row["final_validation_estimate"] = champion_metrics[index]
        row["worst_sector_normalized_p80"] = float(champion_worst[index])
        try:
            m = champion_metrics[index]
            metric_object = Metrics(
                int(m.get("n", 0)), float(m.get("mae", 0.0)),
                float(m.get("p80", 0.0)), float(m.get("p95", 0.0)),
                float(m.get("rmse", 0.0)), float(m.get("bias", 0.0)),
                float(m.get("r2", 0.0)), float(m.get("normalized_mae", 0.0)),
                float(m.get("normalized_p80", 0.0)), float(m.get("normalized_p95", 0.0)),
                float(m.get("score", 0.0)),
            )
            row["quality"] = _quality_label(metric_object, champion_worst[index])
        except Exception:
            pass
    step += 1
    _progress(step, total_steps, "Единый locked benchmark и финальный champion", progress)

    # Final visual-structure guard. It runs after the predictive champion but
    # before stratigraphic projection. The final topology pass therefore remains
    # the last authority and cannot be invalidated by seam/destriping repair.
    artifact_rows: list[dict[str, Any]] = []
    artifact_inputs = [np.asarray(array, dtype=np.float32).copy() for array in full_outputs]
    if settings.artifact_guard_enabled:
        repaired_outputs: list[np.ndarray] = []
        for index, (surface, completed) in enumerate(zip(project.surfaces, artifact_inputs)):
            smooth_reference = _resize(model_bases[index], surface.values.shape, order=1).astype(np.float32)
            smooth_reference[surface.known] = surface.values[surface.known]
            repaired, artifact_diag = repair_extrapolation_artifacts(
                surface.values, surface.known, completed, smooth_reference, surface.robust_scale,
                ArtifactGuardSettings(
                    seam_enabled=bool(settings.seam_guard_enabled),
                    stripe_enabled=bool(settings.stripe_guard_enabled),
                    seam_width=int(settings.seam_guard_width),
                    seam_ratio_trigger=float(settings.seam_guard_ratio_trigger),
                    stripe_ratio_trigger=float(settings.stripe_guard_ratio_trigger),
                ),
            )
            repaired[surface.known] = surface.values[surface.known]
            repaired_outputs.append(repaired)
            artifact_rows.append(artifact_diag)
            surface_reports[index]["artifact_guard"] = artifact_diag
            if artifact_diag.get("applied"):
                _log(
                    f"Artifact guard: {surface.title}; seam={artifact_diag.get('seam', {}).get('applied', False)}; "
                    f"stripe={artifact_diag.get('stripe', {}).get('orientation', 'none')}",
                    log,
                )
        artifact_inputs = repaired_outputs
    else:
        artifact_rows = [{"applied": False, "reason": "disabled"} for _ in project.surfaces]
        for index, row in enumerate(surface_reports):
            row["artifact_guard"] = artifact_rows[index]
    step += 1
    _progress(step, total_steps, "Устранены швы и полосовые артефакты", progress)

    projected, stratigraphy = _project_stratigraphy(
        artifact_inputs, project.surfaces, settings.apply_stratigraphy,
        plateau_guard_enabled=settings.stratigraphy_plateau_guard_enabled,
        max_new_plateau_fraction=settings.stratigraphy_max_new_plateau_fraction,
    )
    # Source equality and the actual interface are mandatory for every export,
    # including disabled artifact repair and exact no-op candidates.
    from .surface_alignment import AlignmentSurface, AlignmentSettings, _build_pair_models
    from .seam_guard import stack_metrics
    anchors=[AlignmentSurface(a.surface_id,a.title,a.header,a.path,None,a.path,z,None,
        a.values,a.known,np.ones_like(z),a.robust_scale,a.median)
        for a,z in zip(project.surfaces,projected)]
    known_changed=sum(int(np.count_nonzero(z[a.known]!=a.values[a.known])) for a,z in zip(project.surfaces,projected))
    interface=stack_metrics(projected,anchors,_build_pair_models(anchors,AlignmentSettings()))
    ray_guard = assess_stage1_rays(projected, [s.known for s in project.surfaces],
                                    stratigraphy.get("relations", []),
                                    max(abs(project.target_header.dx), abs(project.target_header.dy)))
    # Stage 2 repairs isolated conflicts; millions of crossings require a new
    # Stage 1 forecast, not a massive correction that redraws the entire map.
    topology_gate = _assess_stage1_topology(projected, project.surfaces,
                                            stratigraphy.get("relations", []))
    topology_feasible = topology_gate["passed"]
    step += 1
    _progress(step, total_steps, "Проверена согласованность поверхностей", progress)

    for surface, completed, uncertainty, row in zip(project.surfaces, projected, full_uncertainties, surface_reports):
        map_path = maps_dir / f"{surface.surface_id}_completed.grd"
        uncertainty_path = uncertainty_dir / f"{surface.surface_id}_uncertainty.grd"
        preview_path = previews_dir / f"{surface.surface_id}.png"
        write_grd(map_path, project.target_header, completed)
        write_grd(uncertainty_path, project.target_header, uncertainty)
        _save_preview(preview_path, surface, completed, uncertainty)
        row.update({
            "source": str(surface.path), "completed_map": str(map_path),
            "uncertainty_map": str(uncertainty_path), "preview": str(preview_path),
            "known_cells_preserved": bool(np.array_equal(completed[surface.known], surface.values[surface.known])),
            "known_cells": int(np.count_nonzero(surface.known)),
            "predicted_cells": int(np.count_nonzero(~surface.known)),
        })

    gpu_available, gpu_name = _gpu_status()
    report = {
        "schema": SCHEMA,
        "engine_build": ENGINE_BUILD,
        "report_html": str((output_root / "index.html").resolve()),
        "project": str(project.project_path),
        "input_dir": str(project.input_dir), "output_dir": str(project.output_dir),
        "target_grid": project.target_header.to_dict(),
        "elapsed_seconds": time.time() - started,
        "runtime": {"gpu_available": gpu_available, "device": gpu_name},
        "agent": {"model": agent_plan.model, "source": agent_plan.source, "notes": agent_plan.notes},
        "validation_method": {
            "distance_matched": True, "direction_matched": True,
            "worst_sector_gate": True, "known_cells_preserved": True,
            "hard_export_champion_guard": True,
            "description": "Каждый этап текущего запуска является только кандидатом. Перед экспортом его карта повторно сравнивается с лучшим кандидатом, построенным из текущих исходных GRD, по P80, P95, R² и худшему пространственному fold. Внешние отчёты и результаты прошлых запусков не читаются.",
        },
        "export_guard": {
            "enabled": True,
            "policy": "single_run_champion_plus_strict_final_export_gate",
            "exported_stages": [str(stage) for stage in champion_stage],
            "rejected_integrated_candidates": int(sum(
                1 for row in surface_reports
                if row.get("integrated_final_refinement", {}).get("internal_locked_gate_passed")
                and not row.get("integrated_final_refinement", {}).get("export_champion_gate_passed")
            )),
        },
        "artifact_guard": {
            "enabled": bool(settings.artifact_guard_enabled),
            "surfaces_applied": int(sum(1 for row in artifact_rows if row.get("applied"))),
            "seam_repairs": int(sum(1 for row in artifact_rows if row.get("seam", {}).get("applied"))),
            "stripe_repairs": int(sum(1 for row in artifact_rows if row.get("stripe", {}).get("applied"))),
            "policy": "smooth distance/sector routing + final bounded seam/destriping guard",
        },
        "stratigraphy": stratigraphy,
        "input_validation": {"invalid_inputs": project.invalid_inputs,
                             "valid_transformants": len(project.features),
                             "ready": not project.invalid_inputs},
        "known_changed": known_changed,
        "absolute_interface_guard": interface,
        "stage1_boundary_ray_guard": ray_guard,
        "stage1_topology_feasibility": topology_gate,
        "spatial_acceptance": {
            "ready_for_stage_2": bool(not project.invalid_inputs and known_changed==0 and interface["passed"] and ray_guard["passed"] and topology_feasible
                                      and (stratigraphy.get("status") == "PREDICTION_ONLY_TOPOLOGY_PENDING"
                                           or (stratigraphy.get("status") == "PROJECTED_WITHOUT_EXTENSIVE_FLOOR_PLATEAUS"
                                               and stratigraphy.get("crossings_after", 0) == 0))),
            "reason": ("BLOCKED_INVALID_INPUTS" if project.invalid_inputs else
                       "BLOCKED_SOURCE_VALUES_CHANGED" if known_changed else
                       "BLOCKED_MEASUREMENT_FORECAST_INTERFACE" if not interface["passed"] else
                       "BLOCKED_BOUNDARY_RAYS" if not ray_guard["passed"] else
                       "BLOCKED_TOO_MANY_CROSSINGS" if not topology_feasible else
                       stratigraphy.get("status", "unknown")),
            "requires_visual_review": True,
        },
        "joint_model": {k: v for k, v in joint_diagnostics.items() if k != "surfaces"},
        "target_aware_model": {k: v for k, v in target_aware_diagnostics.items() if k != "surfaces"},
        "full_stack_model": {k: v for k, v in full_stack_diagnostics.items() if k != "surfaces"},
        "native_boundary_model": {k: v for k, v in native_boundary_diagnostics.items() if k != "surfaces"},
        "sector_crossfit_model": {k: v for k, v in sector_crossfit_diagnostics.items() if k != "surfaces"},
        "interval_thickness_model": {k: v for k, v in interval_thickness_diagnostics.items() if k != "surfaces"},
        "single_run_candidate_portfolio": high_confidence_portfolio,
        "high_confidence_shadow_portfolio": high_confidence_portfolio,
        "external_history": {
            "enabled": False,
            "loaded_candidates": 0,
            "policy": "current_input_only",
            "ignored_sources": ["current output report", "sibling result folders", "ChampionVault"],
        },
        "persistent_champion_vault": {
            "enabled": False,
            "loaded_candidates": 0,
            "path": None,
            "ignored": True,
        },
        "integrated_final_model": {k: v for k, v in integrated_diagnostics.items() if k != "surfaces"},
        "surfaces": surface_reports,
    }
    json_path = output_root / "quality_report.json"
    csv_path = output_root / "quality_report.csv"
    html_path = output_root / "index.html"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "surface", "quality", "normalized_p80", "normalized_p95", "r2",
            "worst_sector_p80", "transform_gain_percent", "uses_transformants",
            "masked_refinement_applied", "masked_refinement_gain_percent", "masked_refinement_method",
            "joint_refinement_applied", "joint_refinement_gain_percent", "joint_refinement_method", "joint_safe_crossfit_shrink",
            "target_aware_applied", "target_aware_gain_percent", "target_aware_method", "target_aware_shrink", "target_aoa_reliability",
            "full_stack_applied", "full_stack_gain_percent", "full_stack_shrink", "full_stack_method", "native_detail_applied", "native_detail_gain_percent",
            "native_boundary_applied", "native_boundary_gain_percent", "native_boundary_method", "native_boundary_selected_features",
            "sector_crossfit_applied", "sector_crossfit_gain_percent", "sector_crossfit_hard_sector_gain_percent", "sector_high_gap_gain_percent", "sector_reached_high_confidence", "sector_crossfit_method", "sector_crossfit_neighbours",
            "hard_fold_calibration_applied", "hard_fold_calibration_mode", "hard_fold_calibration_beta", "hard_fold_calibration_worst_gain_percent",
            "interval_thickness_applied", "interval_thickness_gain_percent", "interval_thickness_worst_gain_percent", "interval_high_gap_gain_percent", "interval_reached_high_confidence", "interval_thickness_method", "interval_thickness_upper", "interval_thickness_lower",
            "champion_stage", "integrated_final_applied", "integrated_final_gain_percent", "integrated_final_alpha", "integrated_export_guard_passed",
            "locked_benchmark_folds", "stratigraphy_enabled",
            "artifact_guard_applied", "seam_guard_applied", "stripe_guard_applied", "stripe_orientation",
            "known_cells", "predicted_cells", "completed_map",
        ], delimiter=";")
        writer.writeheader()
        for row in surface_reports:
            writer.writerow({
                "surface": row["title"], "quality": row["quality"],
                "normalized_p80": row["validation"]["normalized_p80"],
                "normalized_p95": row["validation"]["normalized_p95"],
                "r2": row["validation"]["r2"],
                "worst_sector_p80": row["worst_sector_normalized_p80"],
                "transform_gain_percent": row["field_experiment"].get("transform_gain_percent"),
                "uses_transformants": row["field_experiment"].get("uses_transformants"),
                "masked_refinement_applied": row.get("masked_extrapolation_refinement", {}).get("applied"),
                "masked_refinement_gain_percent": row.get("masked_extrapolation_refinement", {}).get("validation_gain_percent"),
                "masked_refinement_method": row.get("masked_extrapolation_refinement", {}).get("method"),
                "joint_refinement_applied": row.get("joint_surface_refinement", {}).get("applied"),
                "joint_refinement_gain_percent": row.get("joint_surface_refinement", {}).get("validation_gain_percent"),
                "joint_refinement_method": "safe_crossfit_spatial_ensemble" if row.get("joint_surface_refinement", {}).get("applied") else None,
                "joint_safe_crossfit_shrink": row.get("joint_surface_refinement", {}).get("safe_crossfit_shrink"),
                "target_aware_applied": row.get("target_aware_refinement", {}).get("applied"),
                "target_aware_gain_percent": row.get("target_aware_refinement", {}).get("validation_gain_percent"),
                "target_aware_method": "aoa_multiscale_svc_graph" if row.get("target_aware_refinement", {}).get("applied") else None,
                "target_aware_shrink": row.get("target_aware_refinement", {}).get("safe_crossfit_shrink"),
                "target_aoa_reliability": row.get("target_aware_refinement", {}).get("aoa_target_median_reliability"),
                "full_stack_applied": row.get("full_stack_refinement", {}).get("applied"),
                "full_stack_gain_percent": row.get("full_stack_refinement", {}).get("validation_gain_percent"),
                "full_stack_shrink": row.get("full_stack_refinement", {}).get("safe_crossfit_shrink"),
                "full_stack_method": row.get("full_stack_refinement", {}).get("method"),
                "native_detail_applied": row.get("full_stack_refinement", {}).get("native_detail_transfer", {}).get("applied"),
                "native_detail_gain_percent": row.get("full_stack_refinement", {}).get("native_detail_transfer", {}).get("validation_gain_percent"),
                "native_boundary_applied": row.get("native_boundary_refinement", {}).get("applied"),
                "native_boundary_gain_percent": row.get("native_boundary_refinement", {}).get("validation_gain_percent"),
                "native_boundary_method": row.get("native_boundary_refinement", {}).get("method"),
                "native_boundary_selected_features": " | ".join(row.get("native_boundary_refinement", {}).get("selected_features", [])),
                "sector_crossfit_applied": row.get("sector_crossfit_refinement", {}).get("applied"),
                "sector_crossfit_gain_percent": row.get("sector_crossfit_refinement", {}).get("validation_gain_percent"),
                "sector_crossfit_hard_sector_gain_percent": row.get("sector_crossfit_refinement", {}).get("hard_sector_gain_percent"),
                "sector_high_gap_gain_percent": row.get("sector_crossfit_refinement", {}).get("high_confidence_gap_gain_percent"),
                "sector_reached_high_confidence": row.get("sector_crossfit_refinement", {}).get("reached_high_confidence"),
                "sector_crossfit_method": row.get("sector_crossfit_refinement", {}).get("method"),
                "sector_crossfit_neighbours": " | ".join(row.get("sector_crossfit_refinement", {}).get("neighbour_surfaces", [])),
                "hard_fold_calibration_applied": row.get("sector_crossfit_refinement", {}).get("hard_fold_residual_calibration", {}).get("applied"),
                "hard_fold_calibration_mode": row.get("sector_crossfit_refinement", {}).get("hard_fold_residual_calibration", {}).get("mode"),
                "hard_fold_calibration_beta": row.get("sector_crossfit_refinement", {}).get("hard_fold_residual_calibration", {}).get("beta"),
                "hard_fold_calibration_worst_gain_percent": row.get("sector_crossfit_refinement", {}).get("hard_fold_residual_calibration", {}).get("worst_fold_gain_percent"),
                "interval_thickness_applied": row.get("interval_thickness_refinement", {}).get("applied"),
                "interval_thickness_gain_percent": row.get("interval_thickness_refinement", {}).get("validation_gain_percent"),
                "interval_thickness_worst_gain_percent": row.get("interval_thickness_refinement", {}).get("worst_fold_gain_percent"),
                "interval_high_gap_gain_percent": row.get("interval_thickness_refinement", {}).get("high_confidence_gap_gain_percent"),
                "interval_reached_high_confidence": row.get("interval_thickness_refinement", {}).get("reached_high_confidence"),
                "interval_thickness_method": row.get("interval_thickness_refinement", {}).get("method"),
                "interval_thickness_upper": row.get("interval_thickness_refinement", {}).get("upper_surface"),
                "interval_thickness_lower": row.get("interval_thickness_refinement", {}).get("lower_surface"),
                "champion_stage": row.get("champion_registry", {}).get("selected_stage"),
                "integrated_final_applied": row.get("integrated_final_refinement", {}).get("applied"),
                "integrated_final_gain_percent": row.get("integrated_final_refinement", {}).get("validation_gain_percent"),
                "integrated_final_alpha": row.get("integrated_final_refinement", {}).get("safe_alpha"),
                "integrated_export_guard_passed": row.get("integrated_final_refinement", {}).get("export_champion_gate_passed"),
                "locked_benchmark_folds": len(row.get("integrated_final_refinement", {}).get("locked_fold_checksums", [])),
                "stratigraphy_enabled": stratigraphy.get("enabled"),
                "artifact_guard_applied": row.get("artifact_guard", {}).get("applied"),
                "seam_guard_applied": row.get("artifact_guard", {}).get("seam", {}).get("applied"),
                "stripe_guard_applied": row.get("artifact_guard", {}).get("stripe", {}).get("applied"),
                "stripe_orientation": row.get("artifact_guard", {}).get("stripe", {}).get("orientation"),
                "known_cells": row["known_cells"], "predicted_cells": row["predicted_cells"],
                "completed_map": row["completed_map"],
            })
    html_path.write_text(_html_report(report), encoding="utf-8")

    _progress(total_steps, total_steps, "Готово", progress)
    _log(f"Результаты сохранены: {output_root}", log)
    return report


def self_test(root: str | Path | None = None) -> dict[str, Any]:
    import tempfile
    base = Path(root) if root else Path(tempfile.mkdtemp(prefix="geosurface_self_test_"))
    input_dir = base / "input"
    output_dir = base / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    ny, nx = 66, 94
    header = GridHeader(nx, ny, 0.0, float(nx-1), 0.0, float(ny-1))
    y, x = np.indices((ny, nx), dtype=np.float32)
    gravity = 0.8 * np.sin(x / 18.0) + 0.45 * np.cos((x + y) / 27.0) + 0.0025 * (x - 70) ** 2
    magnetic = np.sin((x - 0.35 * y) / 13.0) + 0.25 * np.cos(y / 9.0)
    boundary = 56 + 5 * np.sin(y / 10.0) - 3 * np.cos(y / 24.0)
    known = x <= boundary
    truths: list[np.ndarray] = []
    for i in range(2):
        truth = (
            -350.0 - 420.0 * i - (1.15 + 0.08 * i) * x - (0.42 - 0.03 * i) * y
            + (26.0 + 5.0 * i) * gravity + (14.0 - 2.0 * i) * magnetic
            + 18.0 * np.sin((x + y) / (21.0 + i * 3.0))
        ).astype(np.float32)
        truths.append(truth)
        source = np.where(known, truth, np.nan).astype(np.float32)
        write_grd(input_dir / f"Поверхности_surface_{i+1}.grd", header, source)
    write_grd(input_dir / "Гравика_gravity.grd", header, gravity.astype(np.float32))
    write_grd(input_dir / "Магнитка_magnetic.grd", header, magnetic.astype(np.float32))
    records: list[GridRecord] = []
    for i in range(2):
        path = input_dir / f"Поверхности_surface_{i+1}.grd"
        records.append(GridRecord(str(path), path.stem, "surface", header, float(known.mean()), int(known.sum()), int((~known).sum()), i, True))
    for filename, role in (("Гравика_gravity.grd", "gravity"), ("Магнитка_magnetic.grd", "magnetic")):
        path = input_dir / filename
        records.append(GridRecord(str(path), path.stem, role, header, 1.0, nx * ny, 0, 999, True))
    project_path = base / "project.json"
    project_path.write_text(json.dumps({
        "schema": SCHEMA, "input_dir": str(input_dir), "output_dir": str(output_dir),
        "files": [row.to_dict() for row in records],
        "target": {"mode": "reference", "reference": str(input_dir / "Гравика_gravity.grd")},
        "settings": asdict(Settings(
            validation_max_dim=52, model_max_dim=72, max_features=2,
            max_training_samples=12000, use_ollama=False,
            enable_neural_candidate=False, apply_stratigraphy=True,
            masked_refinement_max_dim=96, masked_refinement_max_features=2,
            masked_refinement_rows_per_fold=5000,
            target_aware_refinement_max_dim=96, target_aware_refinement_max_features=2,
            target_aware_refinement_rows_per_fold=3500,
            integrated_finalizer_max_dim=96, integrated_finalizer_max_features=2,
            integrated_finalizer_rows_per_fold=3200,
            high_confidence_portfolio_enabled=False,
            persistent_champion_vault_enabled=False,
        )),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    report = run_project(project_path)
    actual_rows: list[dict[str, float]] = []
    for i, row in enumerate(report["surfaces"]):
        _h, result = read_grd(row["completed_map"])
        metrics = _metrics(truths[i][~known], result[~known], _robust_scale(truths[i], known))
        actual_rows.append(_metric_row(metrics))
        if not np.array_equal(result[known], truths[i][known]):
            raise AssertionError("Известные значения изменились")
        if metrics.normalized_p80 > 0.55:
            raise AssertionError(f"Слишком высокая внешняя ошибка self-test: {metrics.normalized_p80:.3f}")
    if report["stratigraphy"].get("crossings_after", 0) != 0:
        raise AssertionError("Остались исправимые пересечения")


    from .extrapolation_refiner import _canonical_base
    ty, tx = np.indices((104, 148), dtype=np.float32)
    grav = 0.8 * np.sin(tx / 18.0) + 0.45 * np.cos((tx + ty) / 27.0) + 0.0025 * (tx - 70) ** 2
    mag = np.sin((tx - 0.35 * ty) / 13.0) + 0.25 * np.cos(ty / 9.0)
    tknown = tx <= (88 + 7 * np.sin(ty / 13.0) - 4 * np.cos(ty / 31.0))
    ttruth = (-350.0 - 1.15 * tx - 0.42 * ty + 26.0 * grav + 14.0 * mag + 18.0 * np.sin((tx + ty) / 21.0)).astype(np.float32)
    tvalues = np.where(tknown, ttruth, np.nan).astype(np.float32)
    tbase = _canonical_base(tvalues, tknown, 17)
    tscale = _robust_scale(ttruth, tknown)
    redundant_features = []
    redundant_names = []
    for feature_scale in (21, 51, 101, 151, 201, 251):
        redundant_features.append((grav + 0.03 * np.sin(tx / feature_scale)).astype(np.float32))
        redundant_names.append(f"gravity_residual_{feature_scale}")
    for feature_scale in (21, 51, 101, 151):
        redundant_features.append((mag + 0.02 * np.cos(ty / feature_scale)).astype(np.float32))
        redundant_names.append(f"magnetic_gradient_{feature_scale}")
    refined = refine_extrapolation(
        tvalues, tknown, tbase, redundant_features, redundant_names, tscale,
        seed=11, max_dim=180, max_features=8, max_rows_per_fold=6000,
        allow_neural=False, use_gpu=False,
    )
    base_external = _metrics(ttruth[~tknown], tbase[~tknown], tscale)
    refined_external = _metrics(ttruth[~tknown], refined.values[~tknown], tscale)
    if not refined.diagnostics.get("applied"):
        raise AssertionError("Masked-extrapolation self-test correction was not accepted")
    if refined_external.normalized_p80 >= base_external.normalized_p80 * 0.85:
        raise AssertionError("Masked-extrapolation self-test did not improve the external zone")


    from .joint_surface_refiner import joint_refine_surfaces, _canonical_base as _joint_base
    jy, jx = np.indices((120, 150), dtype=np.float32)
    jxn = jx / 149.0; jyn = jy / 119.0
    latent1 = np.sin(3*np.pi*jxn)*np.cos(2.2*np.pi*jyn) + 0.5*np.sin(7*np.pi*(jxn+0.3*jyn))
    latent2 = np.exp(-((jxn-0.65)**2+(jyn-0.35)**2)/0.02) - 0.7*np.exp(-((jxn-0.25)**2+(jyn-0.7)**2)/0.03)
    jtrend = 1.5*jxn - 0.8*jyn + 0.4*jxn*jyn
    jrng = np.random.default_rng(123)
    jfeatures = [
        (latent1 + 0.04*jrng.normal(size=latent1.shape)).astype(np.float32),
        (latent2 + 0.04*jrng.normal(size=latent2.shape)).astype(np.float32),
        gaussian_filter(latent1, 2).astype(np.float32), gaussian_filter(latent2, 4).astype(np.float32),
        np.gradient(latent1, axis=1).astype(np.float32), np.gradient(latent1, axis=0).astype(np.float32),
        jtrend.astype(np.float32), np.sin(2*np.pi*jxn).astype(np.float32), np.cos(2*np.pi*jyn).astype(np.float32),
    ]
    jnames = [f"gravity_feature_{i}" if i < 6 else f"magnetic_feature_{i}" for i in range(len(jfeatures))]
    jtruths = [
        (1000+200*i+(300+40*i)*jtrend+(180+20*i)*latent1+(120-10*i)*latent2+20*np.sin((i+1)*np.pi*jxn)).astype(np.float32)
        for i in range(4)
    ]
    jknown = ((jxn < 0.72-0.12*(jyn-0.5)**2) & (jxn > 0.05+0.08*jyn) & (jyn > 0.08) & (jyn < 0.92))
    jknown &= ~((jxn > 0.52) & (jxn < 0.62) & (jyn > 0.68))
    jvalues = [np.where(jknown, truth, np.nan).astype(np.float32) for truth in jtruths]
    jmasks = [jknown.copy() for _ in jtruths]
    jbases = [_joint_base(values, mask, 100+i) for i, (values, mask) in enumerate(zip(jvalues, jmasks))]
    jscales = [_robust_scale(truth, jknown) for truth in jtruths]
    joint_unit = joint_refine_surfaces(
        jvalues, jmasks, jbases, jfeatures, jnames, jscales, [f"surface_{i}" for i in range(4)],
        seed=42, max_dim=120, max_features=8, max_rows_per_fold=2500, allow_neural=False, use_gpu=False,
    )
    if not joint_unit.diagnostics.get("applied"):
        raise AssertionError("Joint multisurface self-test correction was not accepted")
    joint_external = []
    for truth, base_map, refined_map, scale in zip(jtruths, jbases, joint_unit.values, jscales):
        before = _metrics(truth[~jknown], base_map[~jknown], scale)
        after = _metrics(truth[~jknown], refined_map[~jknown], scale)
        if after.normalized_p80 >= before.normalized_p80 * 0.78:
            raise AssertionError("Joint multisurface self-test did not improve the external zone")
        joint_external.append({"base_normalized_p80": before.normalized_p80, "refined_normalized_p80": after.normalized_p80})

    result = {
        "status": "OK", "root": str(base), "actual_external_metrics": actual_rows,
        "joint_refinement_unit": {
            "method": joint_unit.diagnostics.get("method"),
            "selected_features": joint_unit.diagnostics.get("selected_features"),
            "external_metrics": joint_external,
        },
        "masked_refinement_unit": {
            "base_normalized_p80": base_external.normalized_p80,
            "refined_normalized_p80": refined_external.normalized_p80,
            "validation_gain_percent": refined.diagnostics.get("validation_gain_percent"),
            "selected_features": refined.diagnostics.get("selected_features"),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Заполнение структурных поверхностей по трансформантам потенциальных полей")
    parser.add_argument("--project", help="Путь к project.json")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-root")
    args = parser.parse_args(argv)
    try:
        if args.self_test:
            self_test(args.self_test_root)
        else:
            if not args.project:
                raise ValueError("Укажите --project")
            run_project(args.project)
        return 0
    except CancelledError as exc:
        print(str(exc), flush=True)
        return 2
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", flush=True)
        if os.environ.get("GEOSURFACE_DEBUG") == "1":
            raise
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
