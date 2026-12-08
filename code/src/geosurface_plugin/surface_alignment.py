from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, zoom

from .grid_data import GridHeader, headers_equal, read_grd, resample_grid, slugify, write_grd
from . import ENGINE_BUILD
from .spatial_alignment_guard import measure_spatial_artifacts, smooth_correction

ProgressCallback = Callable[[int, int, str], None]
LogCallback = Callable[[str], None]


@dataclass
class AlignmentSettings:
    boundary_repair_enabled: bool = False
    reference_reviewed: bool = False
    write_comparison_gallery: bool = True
    final_acceptance_enabled: bool = True
    repair_radius_cells: int = 12
    repair_spatial_strength: float = 2.0
    repair_iterations: int = 32
    repair_projection_sweeps: int = 240
    max_new_bound_plateau_fraction: float = 0.01
    export_diagnostic_grids: bool = False
    verify_export_readback: bool = True
    geometry_preserving_mode: bool = True
    adaptive_gap_prior_enabled: bool = True
    adaptive_gap_min_fraction: float = 0.20
    hard_transition_fraction: float = 0.10
    hard_projection_sweeps: int = 36
    hard_projection_margin: float = 0.06
    iterations: int = 5
    soft_strength: float = 0.56
    extreme_strength: float = 0.62
    correction_smooth_sigma: float = 0.85
    target_gap_sigma: float = 6.0
    target_context_sigma: float = 24.0
    target_context_weight: float = 0.15  # legacy v7 setting, kept for old configurations
    target_far_median_weight: float = 0.35  # legacy v7 setting
    target_known_transition_cells: float = 24.0
    anomaly_threshold: float = 3.25
    anomaly_min_fraction: float = 0.10
    barrier_quantile: float = 0.86
    barrier_reduction: float = 0.84
    min_relation_overlap: int = 250
    min_positive_fraction: float = 0.80
    floor_abs_tolerance: float = 0.03
    floor_relative_tolerance: float = 1.0e-4
    max_step_fraction_of_gap: float = 0.18
    max_p95_correction_fraction: float = 0.37
    max_single_correction_fraction: float = 0.72
    preserve_known_cells: bool = True
    graph_switch_iteration: int = 3
    graph_anchor_initial: float = 0.13
    graph_anchor_late: float = 0.18
    graph_pair_gain_initial: float = 4.6
    graph_pair_gain_late: float = 3.2
    graph_hard_gain: float = 13.0
    graph_relax_initial: float = 0.96
    graph_relax_late: float = 0.84
    graph_surface_step_fraction: float = 0.16
    graph_spatial_sigma: float = 0.75
    graph_spatial_weight: float = 0.24
    graph_row_chunk: int = 96
    safety_p95_target_fraction: float = 0.36
    safety_max_single_target_fraction: float = 0.70
    safety_tail_fraction: float = 0.049
    safety_p95_budget_levels: tuple[float, ...] = (0.20, 0.24, 0.28, 0.318, 0.36)
    safety_budget_min_score_gain_percent: float = 0.75
    safety_budget_min_anomaly_gain_percent: float = 1.25
    closure_projection_enabled: bool = True
    closure_band_fraction: float = 0.92
    closure_p95_budget_fraction: float = 0.40
    closure_min_soft_reduction_percent: float = 85.0
    closure_min_extreme_reduction_percent: float = 85.0
    closure_min_score_reduction_percent: float = 60.0
    closure_max_coherence_error: float = 0.25
    closure_max_floor_violations: int = 100
    closure_max_floor_deficit: float = 1.0
    closure_min_interval_soft_reduction_percent: float = 85.0
    closure_max_interval_extreme_fraction: float = 0.001
    spatial_guard_enabled: bool = True
    spatial_max_stripe_ratio: float = 1.10
    spatial_max_gradient_artifact_area: float = 0.01
    spatial_max_correction_roughness: float = 1.5
    spatial_max_new_directional_energy: float = 0.008


@dataclass
class AlignmentSurface:
    surface_id: str
    title: str
    header: GridHeader
    completed_path: Path
    uncertainty_path: Path | None
    source_path: Path | None
    values: np.ndarray
    uncertainty: np.ndarray | None
    known_values: np.ndarray | None
    known_mask: np.ndarray
    confidence: np.ndarray
    robust_scale: float
    median: float


@dataclass
class PairModel:
    upper_index: int
    lower_index: int
    upper_id: str
    lower_id: str
    upper_title: str
    lower_title: str
    active: bool
    source: str
    positive_fraction: float
    reference_cells: int
    floor: float
    q05: float
    median: float
    q95: float
    ceiling: float
    hard_anchor_conflicts: int
    statistical_ceiling: float | None = None
    bounds_authority: str | None = None


@dataclass
class PairTarget:
    target: np.ndarray
    reference_mask: np.ndarray
    anomaly_mask: np.ndarray
    soft_tolerance: float
    source: str
    reference_cells: int


def _emit_progress(done: int, total: int, message: str, callback: ProgressCallback | None) -> None:
    if callback:
        callback(done, total, message)
    else:
        print(f"[PROGRESS]|{done}|{total}|{message}", flush=True)


def _emit_log(message: str, callback: LogCallback | None) -> None:
    if callback:
        callback(message)
    else:
        print(f"[LOG]|{message}", flush=True)


def _resolve_path(value: str | Path | None, base: Path) -> Path | None:
    if not value:
        return None
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = (base / p).resolve()
    else:
        p = p.resolve()
    return p


def _robust_scale(values: np.ndarray) -> float:
    finite = np.asarray(values[np.isfinite(values)], dtype=np.float64)
    if finite.size == 0:
        return 1.0
    q05, q95 = np.percentile(finite, [5.0, 95.0])
    scale = float(q95 - q05)
    if not math.isfinite(scale) or scale < 1.0e-6:
        scale = float(np.std(finite))
    return scale if math.isfinite(scale) and scale > 1.0e-6 else 1.0


def _finite_percentile(values: np.ndarray, q: float, default: float = 0.0) -> float:
    finite = np.asarray(values[np.isfinite(values)], dtype=np.float64)
    if finite.size == 0:
        return float(default)
    return float(np.percentile(finite, q))


def _load_source_on_header(path: Path | None, header: GridHeader) -> tuple[np.ndarray | None, np.ndarray]:
    if path is None or not path.is_file():
        return None, np.zeros(header.shape, dtype=bool)
    src_header, src = read_grd(path)
    if not headers_equal(src_header, header):
        src = resample_grid(src_header, src, header)
    known = np.isfinite(src)
    if not known.any():
        return None, known
    return np.asarray(src, dtype=np.float32), known


def _confidence_map(values: np.ndarray, uncertainty: np.ndarray | None, known_mask: np.ndarray) -> np.ndarray:
    shape = values.shape
    distance_conf = np.full(shape, 0.55, dtype=np.float32)
    if known_mask.any() and not known_mask.all():
        dist = distance_transform_edt(~known_mask).astype(np.float32)
        positive = dist[~known_mask]
        scale = float(np.percentile(positive, 70.0)) if positive.size else 1.0
        scale = max(scale, 1.0)
        distance_conf = (0.18 + 0.80 * np.exp(-dist / scale)).astype(np.float32)
    elif known_mask.all():
        distance_conf.fill(1.0)

    if uncertainty is not None:
        u = np.asarray(uncertainty, dtype=np.float32)
        finite = np.isfinite(u) & (u >= 0.0)
        if finite.any():
            us = u[finite]
            pivot = float(np.percentile(us, 70.0))
            if not math.isfinite(pivot) or pivot <= 1.0e-6:
                pivot = float(np.mean(us)) if us.size else 1.0
            pivot = max(pivot, 1.0e-6)
            uncertainty_conf = np.full(shape, 0.35, dtype=np.float32)
            uncertainty_conf[finite] = 1.0 / (1.0 + (u[finite] / pivot) ** 2)
            confidence = np.sqrt(np.clip(distance_conf, 0.05, 1.0) * np.clip(uncertainty_conf, 0.05, 1.0))
        else:
            confidence = distance_conf
    else:
        confidence = distance_conf

    confidence = np.clip(confidence, 0.12, 0.995).astype(np.float32)
    confidence[known_mask] = 1.0
    return confidence


def inspect_stage1_output(stage1_dir: str | Path) -> dict[str, Any]:
    root = Path(stage1_dir).expanduser().resolve()
    report_path = root / "quality_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Не найден quality_report.json в каталоге: {root}")
    report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    surfaces = report.get("surfaces") or []
    if len(surfaces) < 2:
        raise ValueError("Для увязки требуется минимум две поверхности из этапа 1")

    rows: list[dict[str, Any]] = []
    for index, row in enumerate(surfaces):
        completed = _resolve_path(row.get("completed_map"), root)
        if completed is None or not completed.is_file():
            raise FileNotFoundError(f"Не найдена итоговая GRD для поверхности {row.get('title') or index + 1}")
        header, values = read_grd(completed)
        uncertainty = _resolve_path(row.get("uncertainty_map"), root)
        source = _resolve_path(row.get("source"), root)
        rows.append({
            "index": index,
            "surface_id": str(row.get("surface_id") or slugify(str(row.get("title") or f"surface_{index+1}"))),
            "title": str(row.get("title") or completed.stem),
            "completed_map": str(completed),
            "uncertainty_map": str(uncertainty) if uncertainty and uncertainty.is_file() else None,
            "source": str(source) if source and source.is_file() else None,
            "grid": f"{header.nx} x {header.ny}",
            "cell": f"{abs(header.dx):.3f} x {abs(header.dy):.3f}",
            "median": float(np.nanmedian(values)),
            "known_cells": int(row.get("known_cells") or 0),
        })

    inferred = report.get("stratigraphy", {}).get("inferred_order")
    if isinstance(inferred, list) and len(inferred) == len(rows) and sorted(int(v) for v in inferred) == list(range(len(rows))):
        order = [int(v) for v in inferred]
        order_source = "stage1_stratigraphy"
    else:
        order = sorted(range(len(rows)), key=lambda i: rows[i]["median"])
        order_source = "median"

    return {
        "stage1_dir": str(root),
        "report_path": str(report_path),
        "surfaces": rows,
        "order": order,
        "order_source": order_source,
        "ordered_ids": [rows[i]["surface_id"] for i in order],
    }


def _load_surfaces(stage1_dir: Path, order_ids: list[str] | None = None) -> tuple[list[AlignmentSurface], dict[str, Any]]:
    summary = inspect_stage1_output(stage1_dir)
    report = json.loads(Path(summary["report_path"]).read_text(encoding="utf-8-sig"))
    rows = report.get("surfaces") or []
    by_id: dict[str, AlignmentSurface] = {}
    reference_header: GridHeader | None = None

    for index, row in enumerate(rows):
        sid = str(row.get("surface_id") or slugify(str(row.get("title") or f"surface_{index+1}")))
        if sid in by_id:raise ValueError('Повторяется идентификатор поверхности: '+sid)
        title = str(row.get("title") or sid)
        completed_path = _resolve_path(row.get("completed_map"), stage1_dir)
        if completed_path is None or not completed_path.is_file():
            raise FileNotFoundError(f"Не найдена итоговая карта: {title}")
        header, values = read_grd(completed_path)
        if reference_header is None:
            reference_header = header
        elif not headers_equal(reference_header, header):
            values = resample_grid(header, values, reference_header)
            header = reference_header

        uncertainty_path = _resolve_path(row.get("uncertainty_map"), stage1_dir)
        uncertainty = None
        if uncertainty_path is not None and uncertainty_path.is_file():
            uh, u = read_grd(uncertainty_path)
            uncertainty = u if headers_equal(uh, header) else resample_grid(uh, u, header)

        source_path = _resolve_path(row.get("source"), stage1_dir)
        source_values, known_mask = _load_source_on_header(source_path, header)
        confidence = _confidence_map(values, uncertainty, known_mask)
        by_id[sid] = AlignmentSurface(
            surface_id=sid,
            title=title,
            header=header,
            completed_path=completed_path,
            uncertainty_path=uncertainty_path if uncertainty_path and uncertainty_path.is_file() else None,
            source_path=source_path if source_path and source_path.is_file() else None,
            values=np.asarray(values, dtype=np.float32),
            uncertainty=np.asarray(uncertainty, dtype=np.float32) if uncertainty is not None else None,
            known_values=np.asarray(source_values, dtype=np.float32) if source_values is not None else None,
            known_mask=np.asarray(known_mask, dtype=bool),
            confidence=confidence,
            robust_scale=_robust_scale(values),
            median=float(np.nanmedian(values)),
        )

    if order_ids:
        missing = [sid for sid in order_ids if sid not in by_id]
        if missing:
            raise ValueError("Неизвестные идентификаторы поверхностей в порядке: " + ", ".join(missing))
        order = list(order_ids) + [sid for sid in by_id if sid not in order_ids]
    else:
        default_ids = summary.get("ordered_ids") or []
        order = [sid for sid in default_ids if sid in by_id] + [sid for sid in by_id if sid not in default_ids]

    surfaces = [by_id[sid] for sid in order]
    if len(surfaces) < 2:
        raise ValueError("Для увязки требуется минимум две поверхности")
    return surfaces, report


def _relation_key(value: str) -> str:
    return slugify(str(value or "")).lower()


def _stage1_relation_for_pair(stage1_report: dict[str, Any], upper: AlignmentSurface, lower: AlignmentSurface) -> dict[str, Any] | None:
    relations = stage1_report.get("stratigraphy", {}).get("relations") or []
    upper_keys = {_relation_key(upper.surface_id), _relation_key(upper.title)}
    lower_keys = {_relation_key(lower.surface_id), _relation_key(lower.title)}
    for relation in relations:
        if not isinstance(relation, dict) or relation.get("active") is False:
            continue
        u = _relation_key(relation.get("upper") or relation.get("upper_title") or relation.get("upper_id"))
        l = _relation_key(relation.get("lower") or relation.get("lower_title") or relation.get("lower_id"))
        if u in upper_keys and l in lower_keys:
            return relation
    return None


def _pair_reference(upper: AlignmentSurface, lower: AlignmentSurface, settings: AlignmentSettings, stage1_relation: dict[str, Any] | None = None) -> PairModel:
    reference = None
    source = "completed_surfaces"
    if upper.known_values is not None and lower.known_values is not None:
        overlap = upper.known_mask & lower.known_mask
        if int(np.count_nonzero(overlap)) >= settings.min_relation_overlap:
            candidate = lower.known_values[overlap] - upper.known_values[overlap]
            candidate = candidate[np.isfinite(candidate)]
            if candidate.size >= settings.min_relation_overlap:
                reference = candidate.astype(np.float64)
                source = "original_known_overlap"

    if reference is None:
        gap = lower.values - upper.values
        reference = gap[np.isfinite(gap)].astype(np.float64)

    if reference.size == 0:
        return PairModel(0, 0, upper.surface_id, lower.surface_id, upper.title, lower.title, False, source, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    positive_fraction = float(np.mean(reference > 0.0))
    positive = reference[reference > 0.0]
    if positive.size < settings.min_relation_overlap or positive_fraction < settings.min_positive_fraction:
        return PairModel(0, 0, upper.surface_id, lower.surface_id, upper.title, lower.title, False, source, positive_fraction, int(reference.size), 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    q01, q05, q50, q95, q99 = [float(v) for v in np.percentile(positive, [1.0, 5.0, 50.0, 95.0, 99.0])]
    if q05 > 0.10 * max(q50, 1.0e-6):
        floor = max(0.0, min(0.20 * q05, 0.0125 * q50))
    else:
        floor = 0.0
    ceiling = max(q99 * 1.45, q95 * 1.25, q50 * 2.0, floor + 1.0e-6)

    if stage1_relation is not None:
        try:
            rel_floor = float(stage1_relation.get("gap_floor"))
            if math.isfinite(rel_floor) and rel_floor >= 0.0:
                floor = rel_floor
        except Exception:
            pass
        try:
            rel_ceiling = float(stage1_relation.get("gap_ceiling"))
            if math.isfinite(rel_ceiling) and rel_ceiling > floor:
                ceiling = rel_ceiling
        except Exception:
            pass
        try:
            rel_median = float(stage1_relation.get("median_gap"))
            if math.isfinite(rel_median) and rel_median > 0.0:
                q50 = rel_median
        except Exception:
            pass
        try:
            rel_positive = float(stage1_relation.get("positive_fraction"))
            if math.isfinite(rel_positive):
                positive_fraction = rel_positive
        except Exception:
            pass
        source = "stage1_stratigraphy+" + source

    statistical_ceiling=ceiling
    explicit_bounds=bool(stage1_relation and stage1_relation.get('bounds_authority') in
                         ('geologist','external_hard_constraints'))
    if settings.reference_reviewed and 'original_known_overlap' in source and not explicit_bounds:
        # A global quantile ceiling is a screening statistic, not a geological
        # maximum. Never clip a reviewed reference to a ceiling already exceeded
        # by measured thickness. Use a conservative observed envelope with the
        # same 1.45 extrapolation allowance; retain the old screen in the report.
        ceiling=max(ceiling,1.45*float(np.max(positive)))
        source='reviewed_reference_measured_envelope+'+source
    floor_tol = max(settings.floor_abs_tolerance, settings.floor_relative_tolerance * max(q50, 1.0))
    hard_overlap = upper.known_mask & lower.known_mask
    hard_conflicts = int(np.count_nonzero(hard_overlap & ((lower.values - upper.values) < floor - floor_tol)))
    return PairModel(0, 0, upper.surface_id, lower.surface_id, upper.title, lower.title, True, source, positive_fraction, int(reference.size), floor, q05, q50, q95, ceiling, hard_conflicts,statistical_ceiling,
                     stage1_relation.get('bounds_authority') if stage1_relation else None)


def _build_pair_models(surfaces: list[AlignmentSurface], settings: AlignmentSettings, stage1_report: dict[str, Any] | None = None) -> list[PairModel]:
    models: list[PairModel] = []
    stage1_report = stage1_report or {}
    for i in range(len(surfaces) - 1):
        relation = _stage1_relation_for_pair(stage1_report, surfaces[i], surfaces[i + 1])
        model = _pair_reference(surfaces[i], surfaces[i + 1], settings, relation)
        model.upper_index = i
        model.lower_index = i + 1
        models.append(model)
    return models


def _preflight_pair_topology(surfaces: list[AlignmentSurface], pairs: list[PairModel]) -> dict[str, Any]:
    rows = []
    for pair in pairs:
        if not pair.active:
            continue
        upper, lower = surfaces[pair.upper_index], surfaces[pair.lower_index]
        forecast = ~(upper.known_mask & lower.known_mask)
        count = max(int(np.count_nonzero(forecast)), 1)
        crossing = int(np.count_nonzero(forecast &
                    ((lower.values.astype(np.float64) - upper.values) < 0.0)))
        rows.append({"upper": pair.upper_title, "lower": pair.lower_title,
                     "crossings": crossing, "forecast_cells": count,
                     "crossing_fraction": crossing / count})
    fraction = sum(r["crossings"] for r in rows) / max(sum(r["forecast_cells"] for r in rows), 1)
    return {"passed": bool(rows and fraction <= .03 and
                           all(r["crossing_fraction"] <= .07 for r in rows)),
            "crossing_fraction": fraction, "intervals": rows}


def _consensus_barrier(surfaces: list[AlignmentSurface], settings: AlignmentSettings) -> np.ndarray:
    normalized: list[np.ndarray] = []
    for surface in surfaces:
        z = np.asarray(surface.values, dtype=np.float32)
        gy, gx = np.gradient(z)
        g = np.hypot(gx, gy).astype(np.float32)
        scale = _finite_percentile(g, 90.0, 1.0)
        scale = max(scale, 1.0e-6)
        normalized.append(np.clip(g / scale, 0.0, 5.0))
    stack = np.stack(normalized, axis=0)
    consensus = np.nanmedian(stack, axis=0).astype(np.float32)
    finite = consensus[np.isfinite(consensus)]
    if finite.size == 0:
        return np.zeros_like(consensus, dtype=np.float32)
    q0 = float(np.percentile(finite, 100.0 * settings.barrier_quantile))
    q1 = float(np.percentile(finite, 98.0))
    if q1 <= q0 + 1.0e-6:
        return np.zeros_like(consensus, dtype=np.float32)
    barrier = np.clip((consensus - q0) / (q1 - q0), 0.0, 1.0)
    return gaussian_filter(barrier.astype(np.float32), sigma=0.8).astype(np.float32)


def _normalized_gaussian(values: np.ndarray, mask: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    safe = np.where(mask & np.isfinite(values), values, 0.0).astype(np.float32)
    weight = (mask & np.isfinite(values)).astype(np.float32)
    num = gaussian_filter(safe, sigma=sigma, mode="nearest")
    den = gaussian_filter(weight, sigma=sigma, mode="nearest")
    out = np.full(values.shape, np.nan, dtype=np.float32)
    valid = den > 1.0e-4
    out[valid] = num[valid] / den[valid]
    return out, den.astype(np.float32)


def _reference_gap_field(gap0: np.ndarray, upper: AlignmentSurface, lower: AlignmentSurface, pair: PairModel, settings: AlignmentSettings) -> tuple[np.ndarray, np.ndarray, str]:
    reference_mask = upper.known_mask & lower.known_mask & np.isfinite(gap0) & (gap0 > 0.0)
    source = "original_known_overlap"
    if int(np.count_nonzero(reference_mask)) < settings.min_relation_overlap:
        reference_mask = np.isfinite(gap0) & (gap0 > 0.0)
        source = "completed_surface_fallback"

    local, support = _normalized_gaussian(gap0, reference_mask, settings.target_gap_sigma)
    valid_local = np.isfinite(local) & (support > 1.0e-4)
    if not np.any(valid_local):
        local = np.full(gap0.shape, pair.median, dtype=np.float32)
    elif not np.all(valid_local):
        indices = distance_transform_edt(~valid_local, return_distances=False, return_indices=True)
        filled = local.copy()
        missing = ~valid_local
        filled[missing] = local[tuple(axis[missing] for axis in indices)]
        local = filled.astype(np.float32)

    # The earlier target was dominated by the median of the known polygon
    # throughout the outer prediction area. On the seven-map run this labeled
    # ~80% of mutable cells anomalous and forced the closure to erase regional
    # thickness geometry. Let Stage 1 define the broad remote trend instead.
    context = gaussian_filter(gap0.astype(np.float32), sigma=max(settings.target_context_sigma, 2.0), mode="nearest")
    if np.any(reference_mask):
        dist = distance_transform_edt(~reference_mask).astype(np.float32)
        transition = max(float(settings.target_known_transition_cells), 2.0)
        w_known = np.exp(-dist / transition).astype(np.float32)
    else:
        w_known = np.zeros_like(gap0, dtype=np.float32)
    target = (w_known * local + (1.0 - w_known) * context).astype(np.float32)
    source += "+regional_stage1_context_v10"

    lower_clip = max(0.0, pair.floor)
    upper_clip = max(pair.ceiling, lower_clip + 1.0e-6)
    target = np.clip(target, lower_clip, upper_clip).astype(np.float32)
    return target, reference_mask, source


def _target_gap_and_anomaly(gap0: np.ndarray, upper: AlignmentSurface, lower: AlignmentSurface, pair: PairModel, barrier: np.ndarray, settings: AlignmentSettings) -> PairTarget:
    target, reference_mask, source = _reference_gap_field(gap0, upper, lower, pair, settings)
    residual = (gap0 - target).astype(np.float32)
    calibration = residual[reference_mask & np.isfinite(residual)]
    if calibration.size:
        center = float(np.median(calibration))
        mad = float(np.median(np.abs(calibration - center))) * 1.4826
    else:
        mad = 0.0
    soft_tolerance = max(settings.anomaly_threshold * mad, settings.anomaly_min_fraction * max(pair.median, 1.0), 1.0e-3)
    floor_tol = max(settings.floor_abs_tolerance, settings.floor_relative_tolerance * max(pair.median, 1.0))
    hard_low = gap0 < pair.floor - floor_tol
    hard_high = gap0 > pair.ceiling
    soft = np.abs(residual) > soft_tolerance
    soft &= barrier < 0.98
    anomaly = binary_dilation(hard_low | hard_high | soft, iterations=1)
    return PairTarget(target=target, reference_mask=reference_mask, anomaly_mask=anomaly, soft_tolerance=float(soft_tolerance), source=source, reference_cells=int(np.count_nonzero(reference_mask)))


def _pair_counts(z_upper: np.ndarray, z_lower: np.ndarray, pair: PairModel, upper_known: np.ndarray, lower_known: np.ndarray, pair_target: PairTarget | None = None) -> dict[str, int | float]:
    gap = z_lower - z_upper
    immutable = upper_known & lower_known
    mutable = ~immutable
    floor_tol = max(0.03, 1.0e-4 * max(pair.median, 1.0))
    counts: dict[str, int | float] = {
        "crossings": int(np.count_nonzero((gap < -floor_tol) & mutable)),
        "floor_violations": int(np.count_nonzero((gap < pair.floor - floor_tol) & mutable)) if pair.active else 0,
        "extreme_thickness": int(np.count_nonzero((gap > pair.ceiling) & mutable)) if pair.active else 0,
        "hard_anchor_conflicts": int(np.count_nonzero((gap < pair.floor - floor_tol) & immutable)) if pair.active else 0,
        "soft_anomalies": 0,
        "coherence_error": 0.0,
    }
    if pair.active and pair_target is not None:
        residual = np.abs(gap - pair_target.target)
        soft = (residual > pair_target.soft_tolerance) & mutable & pair_target.anomaly_mask
        counts["soft_anomalies"] = int(np.count_nonzero(soft))
        if np.any(soft):
            exceed = residual[soft] - pair_target.soft_tolerance
            counts["coherence_error"] = float(np.mean(exceed) / max(pair.median, 1.0e-6))
    return counts


def _correction_stats(before: np.ndarray, after: np.ndarray, known: np.ndarray, scale: float) -> dict[str, float | int]:
    delta = np.asarray(after - before, dtype=np.float64)
    mask = np.isfinite(delta) & ~known
    values = np.abs(delta[mask])
    signed = delta[mask]
    if values.size == 0:
        return {
            "changed_cells": 0, "mae_correction": 0.0, "rmse_correction": 0.0,
            "p80_correction": 0.0, "p95_correction": 0.0, "max_correction": 0.0,
            "bias_correction": 0.0, "normalized_p95_correction": 0.0,
        }
    return {
        "changed_cells": int(np.count_nonzero(values > 1.0e-6)),
        "mae_correction": float(np.mean(values)),
        "rmse_correction": float(np.sqrt(np.mean(signed ** 2))),
        "p80_correction": float(np.percentile(values, 80.0)),
        "p95_correction": float(np.percentile(values, 95.0)),
        "max_correction": float(np.max(values)),
        "bias_correction": float(np.mean(signed)),
        "normalized_p95_correction": float(np.percentile(values, 95.0) / max(scale, 1.0e-6)),
    }


def _state_score(zs: list[np.ndarray], originals: list[np.ndarray], surfaces: list[AlignmentSurface], pairs: list[PairModel], pair_targets: dict[int, PairTarget] | None = None) -> tuple[float, dict[str, Any]]:
    crossings = 0
    floor_violations = 0
    extremes = 0
    anchor_conflicts = 0
    soft_anomalies = 0
    coherence_terms: list[float] = []
    coherence_cells = 0
    for pindex, pair in enumerate(pairs):
        target_info = pair_targets.get(pindex) if pair_targets else None
        counts = _pair_counts(zs[pair.upper_index], zs[pair.lower_index], pair, surfaces[pair.upper_index].known_mask, surfaces[pair.lower_index].known_mask, target_info)
        crossings += int(counts["crossings"])
        floor_violations += int(counts["floor_violations"])
        extremes += int(counts["extreme_thickness"])
        anchor_conflicts += int(counts["hard_anchor_conflicts"])
        soft_anomalies += int(counts["soft_anomalies"])
        if float(counts["coherence_error"]) > 0.0:
            coherence_terms.append(float(counts["coherence_error"]))
            coherence_cells += int(counts["soft_anomalies"])
    coherence = float(np.mean(coherence_terms)) if coherence_terms else 0.0
    norm_corrections = []
    for z, z0, surface in zip(zs, originals, surfaces):
        mask = ~surface.known_mask
        if np.any(mask):
            delta = np.abs((z - z0)[mask])
            if delta.size:
                norm_corrections.append(float(np.percentile(delta, 95.0)) / max(surface.robust_scale, 1.0e-6))
    p95 = float(max(norm_corrections) if norm_corrections else 0.0)
    score = 1.0e8 * crossings + 1.0e6 * floor_violations + 1.0e3 * extremes + 10.0 * soft_anomalies + 250.0 * coherence + 5.0 * p95
    return score, {
        "crossings": crossings,
        "floor_violations": floor_violations,
        "extreme_thickness": extremes,
        "soft_anomalies": soft_anomalies,
        "hard_anchor_conflicts": anchor_conflicts,
        "coherence_error": coherence,
        "coherence_cells": coherence_cells,
        "max_normalized_p95_correction": p95,
    }


def _restore_known(zs: list[np.ndarray], surfaces: list[AlignmentSurface]) -> None:
    for z, surface in zip(zs, surfaces):
        if surface.known_values is not None and surface.known_mask.any():
            z[surface.known_mask] = surface.known_values[surface.known_mask]


def _trial_from_factor(originals: list[np.ndarray], candidate: list[np.ndarray], surfaces: list[AlignmentSurface], factor: float) -> list[np.ndarray]:
    out = [(z0 + np.float32(factor) * (z1 - z0)).astype(np.float32) for z0, z1 in zip(originals, candidate)]
    _restore_known(out, surfaces)
    return out


def _corrections_within_limits(zs: list[np.ndarray], originals: list[np.ndarray], surfaces: list[AlignmentSurface], settings: AlignmentSettings) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for z, z0, surface in zip(zs, originals, surfaces):
        stats = _correction_stats(z0, z, surface.known_mask, surface.robust_scale)
        if float(stats["normalized_p95_correction"]) > settings.max_p95_correction_fraction:
            reasons.append(f"P95 поправки слишком велик для {surface.title}")
        if float(stats["max_correction"]) > settings.max_single_correction_fraction * max(surface.robust_scale, 1.0e-6):
            reasons.append(f"максимальная поправка слишком велика для {surface.title}")
    return not reasons, reasons


def _spatial_candidate_numeric_checks(metrics: dict[str, Any], before_metrics: dict[str, Any],
                                      score: float, before_score: float, max_correction_ok: bool,
                                      known_preserved: bool, settings: AlignmentSettings) -> dict[str, bool]:
    """Use the same closure budgets for the spatial repair and final acceptance."""
    return {
        "crossings": metrics["crossings"] == 0,
        "floor_violations": metrics["floor_violations"] <= settings.closure_max_floor_violations,
        "soft_reduction": metrics["soft_anomalies"] <= (1.0 - settings.closure_min_soft_reduction_percent / 100.0) * max(before_metrics["soft_anomalies"], 1),
        "extreme_reduction": metrics["extreme_thickness"] <= (1.0 - settings.closure_min_extreme_reduction_percent / 100.0) * max(before_metrics["extreme_thickness"], 1),
        "score_reduction": score <= (1.0 - settings.closure_min_score_reduction_percent / 100.0) * max(before_score, 1),
        "p95_budget": metrics["max_normalized_p95_correction"] <= settings.closure_p95_budget_fraction + 1.0e-4,
        "max_correction": bool(max_correction_ok),
        "known_preserved": bool(known_preserved),
    }


def _adaptive_gap_field(gap: np.ndarray, upper: AlignmentSurface, lower: AlignmentSurface,
                        pair: PairModel, settings: AlignmentSettings) -> tuple[np.ndarray, np.ndarray]:
    """Spatially varying lower bound inferred only from measured interval thickness.

    Deep crossings retain their rank via a monotone rational tail. A constant
    floor clip or saturated softplus would print identical contour plateaus.
    """
    known = upper.known_mask & lower.known_mask
    positive = known & np.isfinite(gap) & (gap > 0)
    if not positive.any():
        raise ValueError(f"Нет положительной известной мощности: {pair.upper_title} → {pair.lower_title}")
    stride = max(1, int(np.ceil(min(gap.shape) / 500)))
    coarse_gap = gap[::stride, ::stride]
    coarse_known = positive[::stride, ::stride]
    # A thin known region can disappear under striding; fall back to the
    # measured median, while still respecting each measured cell at full size.
    if not coarse_known.any():
        coarse_known = np.ones_like(coarse_gap, dtype=bool)
        coarse_gap = np.full_like(coarse_gap, pair.median)
    weights = coarse_known.astype(np.float32)
    signal = np.where(coarse_known, np.clip(coarse_gap, pair.floor, pair.ceiling), 0).astype(np.float32)
    dim = min(coarse_gap.shape)
    def weighted(sigma: float) -> np.ndarray:
        w = gaussian_filter(weights, sigma=sigma)
        return gaussian_filter(signal, sigma=sigma) / np.maximum(w, 1.0e-6)
    local = weighted(max(5.0, .025 * dim))
    broad = weighted(max(15.0, .10 * dim))
    distance = distance_transform_edt(~coarse_known).astype(np.float32)
    blend = np.clip(distance / max(.10 * dim, 1), 0, 1)
    coarse_prior = local * (1-blend) + broad * blend
    if stride == 1:
        prior = coarse_prior
        forecast_distance = distance
    else:
        factors = (gap.shape[0] / coarse_gap.shape[0], gap.shape[1] / coarse_gap.shape[1])
        prior = zoom(coarse_prior, factors, order=1)[:gap.shape[0], :gap.shape[1]]
        forecast_distance = zoom(distance, factors, order=1)[:gap.shape[0], :gap.shape[1]] * stride
    prior = np.clip(prior, max(pair.floor+1.0, .08*pair.median),
                    max(.8*pair.ceiling, pair.floor+1.0)).astype(np.float32)
    fade = np.clip((forecast_distance - 1) / max(.03 * min(gap.shape), 1), 0, 1)
    fade = fade * fade * (3 - 2*fade)
    margin = min(settings.hard_projection_margin, .1*(pair.ceiling-pair.floor))
    lower_field = (pair.floor + margin + settings.adaptive_gap_min_fraction * prior * fade).astype(np.float32)
    tau = np.maximum(.16 * prior, 1.0)
    deficit = np.maximum(lower_field-gap, 0)
    below = lower_field + tau / (1 + deficit / tau)
    t = np.clip((lower_field + 4*tau - gap) / (4*tau), 0, 1)
    t = t*t*(3-2*t)
    desired = np.where(gap < lower_field, below, gap + tau*t)
    desired = np.minimum(desired, pair.ceiling - margin).astype(np.float32)
    return desired, lower_field


def _project_stack_bounds(result: list[np.ndarray], surfaces: list[AlignmentSurface],
                          pairs: list[PairModel], lower_fields: list[np.ndarray | None],
                          settings: AlignmentSettings) -> int:
    """Project each corrected stack onto its local gap bounds with fixed anchors."""
    _restore_known(result, surfaces)
    sweeps_used = 0
    for sweep in range(max(1, settings.hard_projection_sweeps)):
        for pi, pair in enumerate(pairs):
            if not pair.active:
                continue
            ui, li = pair.upper_index, pair.lower_index
            gap = result[li] - result[ui]
            margin = min(settings.hard_projection_margin, .1 * (pair.ceiling - pair.floor))
            difference = (np.clip(gap, lower_fields[pi], pair.ceiling - margin) - gap).astype(np.float32)
            upper_mutable = ~surfaces[ui].known_mask
            lower_mutable = ~surfaces[li].known_mask
            both = upper_mutable & lower_mutable
            result[ui][both] -= .5 * difference[both]
            result[li][both] += .5 * difference[both]
            upper_only = upper_mutable & ~lower_mutable
            lower_only = lower_mutable & ~upper_mutable
            result[ui][upper_only] -= difference[upper_only]
            result[li][lower_only] += difference[lower_only]
        sweeps_used = sweep + 1
        if sweep % 3 == 2:
            unresolved = sum(int(np.count_nonzero(
                ((result[p.lower_index] - result[p.upper_index] > p.ceiling) |
                 (result[p.lower_index] - result[p.upper_index] < p.floor - settings.floor_abs_tolerance)) &
                ~(surfaces[p.upper_index].known_mask & surfaces[p.lower_index].known_mask)))
                for p in pairs if p.active)
            if unresolved == 0:
                break
    _restore_known(result, surfaces)
    return sweeps_used


def _geometry_preserving_alignment(surfaces: list[AlignmentSurface], pairs: list[PairModel],
                                   settings: AlignmentSettings, progress: ProgressCallback | None,
                                   log: LogCallback | None) -> tuple[list[np.ndarray], dict[str, Any], dict[int, PairTarget]]:
    """Correct hard thickness limits without fitting every gap to a regional average.

    The old soft target classifies valid Stage 1 texture as anomalous. Forcing an
    85% reduction of that count redraws whole prediction areas. This path changes
    only gaps at or near physically inadmissible bounds, then anchors the stack
    back to its original surfaces. Known samples are fixed throughout.
    """
    originals = [s.values for s in surfaces]
    barrier = _consensus_barrier(surfaces, settings)
    targets = {i: _target_gap_and_anomaly(originals[p.lower_index] - originals[p.upper_index],
                                          surfaces[p.upper_index], surfaces[p.lower_index], p, barrier, settings)
               for i, p in enumerate(pairs) if p.active}
    before_score, before = _state_score(originals, originals, surfaces, pairs, targets)
    if all(before[name] == 0 for name in ('crossings','floor_violations','extreme_thickness')):
        _emit_log('Увязка не требуется: жёстких межслойных нарушений уже нет.',log)
        checks={'zero_crossings':True,'zero_floor_violations':True,'zero_extreme_thickness':True,
                'known_cells_preserved':True,'new_spatial_artifacts_absent':True,'no_bound_plateaus':True}
        return [z.copy() for z in originals], {
            'applied':False,'no_alignment_required':True,'before_score':before_score,'best_score':before_score,
            'before':before,'after':before.copy(),
            'improvement':{k:0. for k in ('score_percent','floor_violations_percent','extreme_thickness_percent','soft_anomalies_percent','coherence_error_percent')},
            'closure_gate':{'passed':False,'status':'NO_ALIGNMENT_REQUIRED','hard_repair_passed':True,
                            'checks':checks,'reason':'No hard interval violations; geology review remains required'},
            'spatial_guard':{'enabled':True,'passed':True,'after_repair':{'maps':[]}},
            'floor_plateaus':[],'safety_reasons':[],
            'geometry_preserving':{'mode':'already_consistent','sweeps':0},
            'optimizer':'joint_stack_already_consistent'},targets
    _emit_progress(0, 2, "Коррекция только недопустимых мощностей", progress)

    desired_gaps: list[np.ndarray] = []
    adaptive_lowers: list[np.ndarray | None] = []
    affected = np.zeros_like(originals[0], dtype=bool)
    for pair in pairs:
        gap = originals[pair.lower_index] - originals[pair.upper_index]
        if not pair.active:
            desired_gaps.append(gap)
            adaptive_lowers.append(None)
            continue
        if settings.adaptive_gap_prior_enabled:
            desired, lower_field = _adaptive_gap_field(gap, surfaces[pair.upper_index],
                                                       surfaces[pair.lower_index], pair, settings)
        else:
            margin = min(settings.hard_projection_margin, .1*(pair.ceiling-pair.floor))
            lower_field = np.full_like(gap, pair.floor+margin)
            desired = np.clip(gap, lower_field, pair.ceiling-margin).astype(np.float32)
        affected |= np.abs(desired - gap) > 1.0e-5
        desired_gaps.append(desired)
        adaptive_lowers.append(lower_field)

    cumulative = [np.zeros_like(originals[0], dtype=np.float32)]
    for gap in desired_gaps:
        cumulative.append((cumulative[-1] + gap).astype(np.float32))
    numerator = np.zeros_like(originals[0], dtype=np.float32)
    denominator = np.zeros_like(originals[0], dtype=np.float32)
    for z0, c, surface in zip(originals, cumulative, surfaces):
        w = (0.15 + 2.5 * surface.confidence**2) / max(surface.robust_scale, 1.0e-6)**2
        numerator += w * (z0 - c)
        denominator += w
    offset = numerator / np.maximum(denominator, 1.0e-12)
    result = [(offset + c).astype(np.float32) for c in cumulative]
    for z, z0 in zip(result, originals):
        z[~affected] = z0[~affected]
    _restore_known(result, surfaces)
    _emit_progress(1, 2, "Увязка границы известных данных", progress)

    # First enforce all interval constraints. If that creates texture, smooth
    # only the correction, project again and measure the resulting maps.
    sweeps_used = _project_stack_bounds(result, surfaces, pairs, adaptive_lowers, settings)
    first_candidate = result

    def assess(candidate: list[np.ndarray]) -> tuple[float, dict, list[dict], list[dict], bool, list[str]]:
        candidate_score, candidate_metrics = _state_score(candidate, originals, surfaces, pairs, targets)
        known_ok = all(s.known_values is None or np.array_equal(z[s.known_mask], s.known_values[s.known_mask])
                       for z, s in zip(candidate, surfaces))
        plateau = []
        for pi, pair in enumerate(pairs):
            if not pair.active:
                continue
            ui, li = pair.upper_index, pair.lower_index
            mutable = ~(surfaces[ui].known_mask & surfaces[li].known_mask)
            count = max(int(np.count_nonzero(mutable)), 1)
            before_gap = originals[li] - originals[ui]
            after_gap = candidate[li] - candidate[ui]
            tolerance = max(.15, 1.0e-4 * pair.median)
            bound = adaptive_lowers[pi]
            near_bound = int(np.count_nonzero(mutable & (np.abs(after_gap - bound) < tolerance)))
            plateau.append({"upper": pair.upper_title, "lower": pair.lower_title,
                            "forecast_cells": count,
                            "constant_floor_fraction": float(np.count_nonzero(
                                mutable & (np.abs(after_gap - pair.floor) < tolerance)) / count),
                            "adaptive_bound_before": int(np.count_nonzero(
                                mutable & (np.abs(before_gap - bound) < tolerance))),
                            "adaptive_bound_after": near_bound,
                            "adaptive_bound_fraction": near_bound / count})
        spatial_rows = []
        for i, surface in enumerate(surfaces):
            m = measure_spatial_artifacts(originals[i], candidate[i], ~surface.known_mask, surface.robust_scale)
            spatial_rows.append({"kind": "surface", "map": surface.title, **m})
        for pair in pairs:
            if pair.active:
                ui, li = pair.upper_index, pair.lower_index
                g0, g1 = originals[li]-originals[ui], candidate[li]-candidate[ui]
                mutable = ~(surfaces[ui].known_mask & surfaces[li].known_mask)
                m = measure_spatial_artifacts(g0, g1, mutable, max(pair.median, _robust_scale(g0)))
                spatial_rows.append({"kind": "thickness", "map": f"{pair.upper_title} → {pair.lower_title}", **m})
        spatial_ok = True
        for row in spatial_rows:
            local = row["directional_tiles"] < 16 and row["gradient_artifact_area"] < .002
            spatial_ok &= (row["gradient_artifact_area"] <= settings.spatial_max_gradient_artifact_area
                           and row["correction_roughness"] <= max(settings.spatial_max_correction_roughness, 3.8)
                           and (local or (row["stripe_ratio"] <= settings.spatial_max_stripe_ratio
                                          and row["new_directional_energy"] <= settings.spatial_max_new_directional_energy)))
        plateau_ok = all(row["constant_floor_fraction"] <= .015 and
                         row["adaptive_bound_fraction"] <= .015 for row in plateau)
        reasons = []
        for name, condition in (("crossings", candidate_metrics["crossings"] == 0),
                                ("floor_violations", candidate_metrics["floor_violations"] == 0),
                                ("extreme_thickness", candidate_metrics["extreme_thickness"] == 0),
                                ("known_cells", known_ok), ("spatial_artifacts", spatial_ok),
                                ("bound_plateaus", plateau_ok)):
            if not condition:
                reasons.append(name)
        return candidate_score, candidate_metrics, plateau, spatial_rows, known_ok, reasons

    score, after, plateau_rows, spatial_rows, known_preserved, reasons = assess(result)
    trials = [{"variant": "direct", "crossings": after["crossings"],
               "extreme_thickness": after["extreme_thickness"], "reasons": reasons}]
    first_rows = spatial_rows
    selected = "direct"
    if reasons and settings.spatial_guard_enabled:
        for sigma, strength in ((3.0, .55), (8.0, .80), (16.0, .95)):
            trial = [smooth_correction(z0, z1, s.known_mask, barrier, sigma, strength)
                     for z0, z1, s in zip(originals, first_candidate, surfaces)]
            sweeps = _project_stack_bounds(trial, surfaces, pairs, adaptive_lowers, settings)
            trial_score, metrics, plateaus, rows, known_ok, trial_reasons = assess(trial)
            variant = f"correction_sigma_{sigma:g}_strength_{strength:g}"
            trials.append({"variant": variant, "crossings": metrics["crossings"],
                           "extreme_thickness": metrics["extreme_thickness"],
                           "reasons": trial_reasons, "sweeps": sweeps})
            _emit_log(f"Spatial repair {variant}: crossings={metrics['crossings']}; "
                      f"reasons={','.join(trial_reasons) or 'passed'}", log)
            if not trial_reasons:
                result, score, after = trial, trial_score, metrics
                plateau_rows, spatial_rows, known_preserved = plateaus, rows, known_ok
                sweeps_used, selected, reasons = sweeps, variant, []
                break
    hard_ok = not reasons
    candidate_diagnostics = {"before_rollback": after, "reasons": reasons,
                             "trials": trials, "spatial_maps": spatial_rows}
    spatial = {"enabled": True, "passed": hard_ok,
               "before_repair": {"maps": first_rows},
               "after_repair": {"maps": spatial_rows},
               "selected_repair": {"variant": selected, "sweeps": sweeps_used},
               "trials": trials}
    spatial_ok = "spatial_artifacts" not in reasons
    plateau_ok = "bound_plateaus" not in reasons
    if not hard_ok:
        result = [z.copy() for z in originals]
        score, after = before_score, before
        for row in plateau_rows:
            row["candidate_adaptive_bound_after"] = row["adaptive_bound_after"]
            row["adaptive_bound_after"] = row["adaptive_bound_before"]
            row["adaptive_bound_fraction"] = row["adaptive_bound_before"] / row["forecast_cells"]
        _emit_log(f"Увязка отклонена: {', '.join(reasons)}. Кандидаты и причины в отчёте.", log)
    reduction = lambda b, a: 100.0 * (b-a) / max(b, 1)
    improvements = {"score_percent": reduction(before_score, score),
                    "floor_violations_percent": reduction(before["floor_violations"], after["floor_violations"]),
                    "extreme_thickness_percent": reduction(before["extreme_thickness"], after["extreme_thickness"]),
                    "soft_anomalies_percent": reduction(before["soft_anomalies"], after["soft_anomalies"]),
                    "coherence_error_percent": reduction(before["coherence_error"], after["coherence_error"])}
    # The legacy soft anomaly count is advisory: on this dataset it labels a
    # large fraction of valid Stage 1 geometry. It cannot certify readiness.
    checks = {"zero_crossings": after["crossings"] == 0,
              "zero_floor_violations": after["floor_violations"] == 0,
              "zero_extreme_thickness": after["extreme_thickness"] == 0,
              "known_cells_preserved": known_preserved,
              "new_spatial_artifacts_absent": spatial_ok,
              "no_bound_plateaus": plateau_ok}
    gate = {"passed": False, "status": "NEEDS_GEOLOGY_REVIEW" if hard_ok else "REJECTED_CANDIDATE",
            "checks": checks, "hard_repair_passed": bool(hard_ok),
            "reason": ("soft target is not independently validated against geology; existing Stage 1 texture requires review"
                       if hard_ok else "candidate rejected: " + ", ".join(reasons)),
            "spatial_artifacts": spatial}
    _emit_progress(2, 2, "Сохранена геометрия Stage 1", progress)
    return result, {"applied": bool(hard_ok), "before_score": before_score, "best_score": score,
                    "before": before, "after": after, "improvement": improvements,
                    "candidate_diagnostics": candidate_diagnostics,
                    "closure_gate": gate, "spatial_guard": spatial,
                    "floor_plateaus": plateau_rows,
                    "safety_reasons": reasons,
                    "geometry_preserving": {"mode": "adaptive_gap_prior", "sweeps": sweeps_used,
                                             "legacy_soft_target_advisory": True},
                    "optimizer": "adaptive_gap_prior_v15"}, targets


def _align_arrays(surfaces: list[AlignmentSurface], pairs: list[PairModel], settings: AlignmentSettings, progress: ProgressCallback | None = None, log: LogCallback | None = None) -> tuple[list[np.ndarray], dict[str, Any], dict[int, PairTarget]]:
    if settings.boundary_repair_enabled:
        from .global_correction import repair_global_candidate
        from .local_stack_alignment import assess, interval_metrics, totals
        from .seam_guard import stack_metrics
        originals=[s.values for s in surfaces]
        candidate,solver=repair_global_candidate(surfaces,pairs,log=log or (lambda _:None))
        after,checks,spatial,plateaus,rays=assess(originals,candidate,surfaces,pairs,settings)
        checks['linear_solver_verified']=solver['linear_solver_verified']
        passed=all(checks.values());warnings=[]
        if after['known_crossings'] or after['hard_anchor_conflicts'] or after['known_extremes']:
            warnings.append(dict(kind='immutable_input_interval_conflicts',known_crossings=after['known_crossings'],below_minimum=after['hard_anchor_conflicts'],above_maximum=after['known_extremes']))
        status=('READY_FOR_STAGE_3_WITH_INPUT_WARNINGS' if warnings else 'READY_FOR_STAGE_3') if passed else 'BLOCKED_STAGE_2'
        gate=dict(passed=passed,status=status,checks=checks,hard_repair_passed=passed,input_warnings=warnings,
            scope='forecast_geometry_and_correction_artifacts',reason=', '.join(k for k,v in checks.items() if not v) or 'All geometry checks passed',prediction_accuracy_used_for_acceptance=False)
        changed=any(not np.array_equal(a,b) for a,b in zip(originals,candidate))
        diag=dict(optimizer='global_correction_then_joint_topology_projection',solver=solver,
            before=totals(interval_metrics(originals,surfaces,pairs)),after=after,applied=changed,
            no_alignment_required=not changed,closure_gate=gate,spatial_guard={'enabled':True,'passed':bool(checks['new_spatial_artifacts_absent']),'after_repair':{'maps':spatial}},
            absolute_interface_guard=stack_metrics(candidate,surfaces,pairs),ray_guard=rays,
            bound_plateaus=plateaus,input_warnings=warnings,safety_reasons=[k for k,v in checks.items() if not v])
        return candidate,diag,{}
    if settings.final_acceptance_enabled:
        from .local_stack_alignment import align_local_stack
        return align_local_stack(surfaces, pairs, settings, progress, log)
    if settings.geometry_preserving_mode:
        return _geometry_preserving_alignment(surfaces, pairs, settings, progress, log)
    originals = [np.asarray(s.values, dtype=np.float32).copy() for s in surfaces]
    barrier = _consensus_barrier(surfaces, settings)
    pair_targets: dict[int, PairTarget] = {}
    for index, pair in enumerate(pairs):
        if pair.active:
            upper_surface = surfaces[pair.upper_index]
            lower_surface = surfaces[pair.lower_index]
            gap0 = originals[pair.lower_index] - originals[pair.upper_index]
            pair_targets[index] = _target_gap_and_anomaly(gap0, upper_surface, lower_surface, pair, barrier, settings)
            info = pair_targets[index]
            _emit_log(
                f"Интервал {upper_surface.title} → {lower_surface.title}: "
                f"target={info.source}, reference={info.reference_cells}, tolerance={info.soft_tolerance:.3f}",
                log,
            )

    def mobility(surface: AlignmentSurface) -> np.ndarray:
        return np.where(
            ~surface.known_mask,
            np.clip(1.02 - surface.confidence, 0.02, 0.95),
            0.0,
        ).astype(np.float32)

    mobilities = [mobility(s) for s in surfaces]

    def topology_safe_from_delta(delta_state: list[np.ndarray]) -> list[np.ndarray]:
        alpha = np.ones_like(originals[0], dtype=np.float32)
        for pair in pairs:
            if not pair.active:
                continue
            ui, li = pair.upper_index, pair.lower_index
            gap0 = originals[li] - originals[ui]
            dgap = delta_state[li] - delta_state[ui]
            floor_tol = max(
                settings.floor_abs_tolerance,
                settings.floor_relative_tolerance * max(pair.median, 1.0),
            )
            shrinking = dgap < 0.0

            crossing_bound = np.float32(-floor_tol + 0.05 * floor_tol)
            mask = (gap0 >= crossing_bound) & shrinking & np.isfinite(gap0) & np.isfinite(dgap)
            if np.any(mask):
                a = (gap0[mask] - crossing_bound) / np.maximum(-dgap[mask], 1.0e-12)
                alpha[mask] = np.minimum(alpha[mask], np.clip(a, 0.0, 1.0).astype(np.float32))

            lower_bound = np.float32(pair.floor - floor_tol + 0.05 * floor_tol)
            mask = (gap0 >= lower_bound) & shrinking & np.isfinite(gap0) & np.isfinite(dgap)
            if np.any(mask):
                a = (gap0[mask] - lower_bound) / np.maximum(-dgap[mask], 1.0e-12)
                alpha[mask] = np.minimum(alpha[mask], np.clip(a, 0.0, 1.0).astype(np.float32))

            upper_bound = np.float32(pair.ceiling)
            widening = dgap > 0.0
            mask = (gap0 <= upper_bound) & widening & np.isfinite(gap0) & np.isfinite(dgap)
            if np.any(mask):
                a = (upper_bound - gap0[mask]) / np.maximum(dgap[mask], 1.0e-12)
                alpha[mask] = np.minimum(alpha[mask], np.clip(a, 0.0, 1.0).astype(np.float32))

        alpha = np.clip(alpha * np.float32(0.995), 0.0, 1.0).astype(np.float32)
        out = [(z0 + alpha * d).astype(np.float32) for z0, d in zip(originals, delta_state)]
        if settings.preserve_known_cells:
            _restore_known(out, surfaces)
        return out

    def solve_vertical_graph(current: list[np.ndarray], iteration: int) -> list[np.ndarray]:
        early = iteration < settings.graph_switch_iteration
        anchor = settings.graph_anchor_initial if early else settings.graph_anchor_late
        pair_gain = settings.graph_pair_gain_initial if early else settings.graph_pair_gain_late
        relax = settings.graph_relax_initial if early else settings.graph_relax_late
        ny, nx = originals[0].shape
        n_surface = len(surfaces)
        row_chunk = max(16, int(settings.graph_row_chunk))
        out = [z.copy() for z in current]

        for y0 in range(0, ny, row_chunk):
            y1 = min(ny, y0 + row_chunk)
            shape = (y1 - y0, nx)
            diag = [np.zeros(shape, dtype=np.float32) for _ in range(n_surface)]
            rhs = [np.zeros(shape, dtype=np.float32) for _ in range(n_surface)]
            sup = [np.zeros(shape, dtype=np.float32) for _ in range(n_surface - 1)]
            sub = [np.zeros(shape, dtype=np.float32) for _ in range(n_surface - 1)]

            for i, surface in enumerate(surfaces):
                mutable = ~surface.known_mask[y0:y1]
                conf = surface.confidence[y0:y1]
                scale2 = max(surface.robust_scale, 1.0e-6) ** 2
                retention = (anchor * (0.20 + 3.0 * conf * conf) / scale2).astype(np.float32)
                diag[i][mutable] += retention[mutable]

            for pindex, pair in enumerate(pairs):
                if not pair.active or pindex not in pair_targets:
                    continue
                ui, li = pair.upper_index, pair.lower_index
                target_info = pair_targets[pindex]
                gap = current[li][y0:y1] - current[ui][y0:y1]
                desired = (target_info.target[y0:y1] - gap).astype(np.float32)
                tol = np.float32(max(target_info.soft_tolerance, 1.0e-6))
                standardized = np.abs(desired) / tol
                severity = np.clip((standardized - np.float32(0.55)) / np.float32(1.8), 0.0, 3.0).astype(np.float32)
                hard = ((gap < pair.floor) | (gap > pair.ceiling)).astype(np.float32)
                characteristic = max(float(tol), 0.15 * max(pair.median, 1.0), 1.0)
                edge_factor = np.clip(1.0 - 0.70 * barrier[y0:y1], 0.18, 1.0).astype(np.float32)
                weight = (
                    (pair_gain * (0.05 + severity * severity) + settings.graph_hard_gain * hard)
                    / (characteristic * characteristic)
                ).astype(np.float32)
                weight *= edge_factor
                weight = np.where(standardized > 0.70, weight, 0.0).astype(np.float32)

                upper_known = surfaces[ui].known_mask[y0:y1]
                lower_known = surfaces[li].known_mask[y0:y1]
                upper_mutable = ~upper_known
                lower_mutable = ~lower_known
                both = upper_mutable & lower_mutable
                upper_only = upper_mutable & lower_known
                lower_only = upper_known & lower_mutable

                if np.any(both):
                    w = np.where(both, weight, 0.0).astype(np.float32)
                    diag[ui] += w
                    diag[li] += w
                    sup[ui] -= w
                    sub[ui] -= w
                    rhs[ui] -= w * desired
                    rhs[li] += w * desired
                if np.any(upper_only):
                    w = np.where(upper_only, weight, 0.0).astype(np.float32)
                    diag[ui] += w
                    rhs[ui] -= w * desired
                if np.any(lower_only):
                    w = np.where(lower_only, weight, 0.0).astype(np.float32)
                    diag[li] += w
                    rhs[li] += w * desired

            cp: list[np.ndarray | None] = [None] * (n_surface - 1)
            dp: list[np.ndarray] = [np.zeros(shape, dtype=np.float32) for _ in range(n_surface)]
            den0 = np.where(diag[0] > 1.0e-12, diag[0], 1.0).astype(np.float32)
            cp[0] = sup[0] / den0
            dp[0] = rhs[0] / den0
            for i in range(1, n_surface):
                assert cp[i - 1] is not None
                den = diag[i] - sub[i - 1] * cp[i - 1]
                den = np.where(np.abs(den) > 1.0e-12, den, 1.0).astype(np.float32)
                if i < n_surface - 1:
                    cp[i] = sup[i] / den
                dp[i] = (rhs[i] - sub[i - 1] * dp[i - 1]) / den

            solution: list[np.ndarray] = [np.zeros(shape, dtype=np.float32) for _ in range(n_surface)]
            solution[-1] = dp[-1]
            for i in range(n_surface - 2, -1, -1):
                assert cp[i] is not None
                solution[i] = dp[i] - cp[i] * solution[i + 1]

            for i, surface in enumerate(surfaces):
                step = solution[i]
                max_step = np.float32(settings.graph_surface_step_fraction * max(surface.robust_scale, 1.0))
                step = np.clip(step, -max_step, max_step).astype(np.float32)
                mutable = ~surface.known_mask[y0:y1]
                block = out[i][y0:y1]
                current_block = current[i][y0:y1]
                block[mutable] = (current_block[mutable] + np.float32(relax) * step[mutable]).astype(np.float32)

        if settings.preserve_known_cells:
            _restore_known(out, surfaces)

        for i, surface in enumerate(surfaces):
            delta = (out[i] - originals[i]).astype(np.float32)
            if settings.graph_spatial_sigma > 0.0 and settings.graph_spatial_weight > 0.0:
                smooth = gaussian_filter(delta, sigma=settings.graph_spatial_sigma, mode="nearest").astype(np.float32)
                weight = (
                    settings.graph_spatial_weight
                    * (1.0 - np.clip(barrier, 0.0, 1.0))
                    * (1.0 - surface.confidence)
                ).astype(np.float32)
                delta = ((1.0 - weight) * delta + weight * smooth).astype(np.float32)

            adaptive_cap = (
                max(surface.robust_scale, 1.0)
                * (settings.max_p95_correction_fraction + 0.30 * np.clip(1.0 - surface.confidence, 0.0, 1.0))
            ).astype(np.float32)
            absolute_cap = np.float32(settings.max_single_correction_fraction * max(surface.robust_scale, 1.0))
            adaptive_cap = np.minimum(adaptive_cap, absolute_cap).astype(np.float32)
            delta = np.clip(delta, -adaptive_cap, adaptive_cap).astype(np.float32)
            out[i] = (originals[i] + delta).astype(np.float32)

        if settings.preserve_known_cells:
            _restore_known(out, surfaces)
        return out

    def quantile_topology_gate(candidate: list[np.ndarray], p95_fraction: float | None = None) -> tuple[list[np.ndarray], np.ndarray]:
        p95_fraction = float(settings.safety_p95_target_fraction if p95_fraction is None else p95_fraction)
        alpha = np.ones_like(originals[0], dtype=np.float32)

        for z0, z1, surface in zip(originals, candidate, surfaces):
            delta = np.abs(z1 - z0).astype(np.float32)
            mutable = ~surface.known_mask
            scale = max(surface.robust_scale, 1.0e-6)
            cap = settings.safety_max_single_target_fraction * scale
            over = mutable & (delta > cap)
            if np.any(over):
                alpha[over] = np.minimum(
                    alpha[over],
                    (cap / np.maximum(delta[over], 1.0e-12)).astype(np.float32),
                )

        for z0, z1, surface in zip(originals, candidate, surfaces):
            delta = np.abs(z1 - z0).astype(np.float32)
            mutable = ~surface.known_mask
            scale = max(surface.robust_scale, 1.0e-6)
            p95_cap = p95_fraction * scale
            values = (alpha[mutable] * delta[mutable]).astype(np.float32)
            n = int(values.size)
            if n == 0:
                continue
            allowed_tail = max(1, int(math.floor(settings.safety_tail_fraction * n)))
            exceed = np.flatnonzero(values > p95_cap)
            if exceed.size <= allowed_tail:
                continue
            exceed_values = values[exceed]
            cut = float(np.partition(exceed_values, exceed_values.size - allowed_tail)[exceed_values.size - allowed_tail])
            current = alpha * delta
            to_cap = mutable & (current > p95_cap) & (current < cut)
            if int(np.count_nonzero(to_cap)) < int(exceed.size - allowed_tail):
                to_cap = mutable & (current > p95_cap) & (current <= cut)
            if np.any(to_cap):
                alpha[to_cap] = np.minimum(
                    alpha[to_cap],
                    (p95_cap / np.maximum(delta[to_cap], 1.0e-12)).astype(np.float32),
                )

        alpha = np.clip(alpha * np.float32(0.998), 0.0, 1.0).astype(np.float32)
        out = [(z0 + alpha * (z1 - z0)).astype(np.float32) for z0, z1 in zip(originals, candidate)]
        if settings.preserve_known_cells:
            _restore_known(out, surfaces)
        return out, alpha

    def closure_gap_projection(base_state: list[np.ndarray]) -> tuple[list[np.ndarray], dict[str, Any]]:
        if not settings.closure_projection_enabled:
            return [z.copy() for z in base_state], {"enabled": False}

        all_mutable = np.ones_like(originals[0], dtype=bool)
        for surface in surfaces:
            all_mutable &= ~surface.known_mask
        mutable_cells = int(np.count_nonzero(all_mutable))
        if mutable_cells == 0:
            return [z.copy() for z in base_state], {"enabled": True, "mutable_stack_cells": 0, "applied": False}

        desired_gaps: list[np.ndarray] = []
        for pindex, pair in enumerate(pairs):
            if not pair.active or pindex not in pair_targets:
                desired_gaps.append((base_state[pair.lower_index] - base_state[pair.upper_index]).astype(np.float32))
                continue
            info = pair_targets[pindex]
            gap = (base_state[pair.lower_index] - base_state[pair.upper_index]).astype(np.float32)
            tol = float(max(info.soft_tolerance, 1.0e-6))
            band = float(np.clip(settings.closure_band_fraction, 0.50, 0.995)) * tol
            low = (info.target - np.float32(band)).astype(np.float32)
            high = (info.target + np.float32(band)).astype(np.float32)
            desired = np.clip(gap, low, high).astype(np.float32)
            floor_tol = max(settings.floor_abs_tolerance, settings.floor_relative_tolerance * max(pair.median, 1.0))
            hard_margin = max(0.05 * tol, floor_tol)
            lower_guard = float(pair.floor + hard_margin)
            upper_guard = float(pair.ceiling - 0.05 * tol)
            if upper_guard <= lower_guard:
                upper_guard = float(pair.ceiling)
                lower_guard = min(lower_guard, upper_guard - 1.0e-6)
            desired = np.clip(desired, np.float32(lower_guard), np.float32(upper_guard)).astype(np.float32)
            desired_gaps.append(desired)

        cumulative: list[np.ndarray] = [np.zeros_like(originals[0], dtype=np.float32)]
        for desired in desired_gaps:
            cumulative.append((cumulative[-1] + desired).astype(np.float32))

        numerator = np.zeros_like(originals[0], dtype=np.float64)
        denominator = np.zeros_like(originals[0], dtype=np.float64)
        for i, surface in enumerate(surfaces):
            scale2 = max(surface.robust_scale, 1.0e-6) ** 2
            weight = (0.15 + 2.5 * surface.confidence.astype(np.float64) ** 2) / scale2
            numerator += weight * (base_state[i].astype(np.float64) - cumulative[i].astype(np.float64))
            denominator += weight
        offset = (numerator / np.maximum(denominator, 1.0e-12)).astype(np.float32)

        raw = [z.copy() for z in base_state]
        for i, surface in enumerate(surfaces):
            projected = (offset + cumulative[i]).astype(np.float32)
            raw[i][all_mutable] = projected[all_mutable]
        if settings.preserve_known_cells:
            _restore_known(raw, surfaces)

        raw_score, raw_metrics = _state_score(raw, originals, surfaces, pairs, pair_targets)
        safe, alpha = quantile_topology_gate(raw, settings.closure_p95_budget_fraction)
        safe_score, safe_metrics = _state_score(safe, originals, surfaces, pairs, pair_targets)
        alpha_values = alpha[np.isfinite(alpha)]
        return safe, {
            "enabled": True,
            "mutable_stack_cells": mutable_cells,
            "band_fraction": float(settings.closure_band_fraction),
            "p95_budget_fraction": float(settings.closure_p95_budget_fraction),
            "raw_score": float(raw_score),
            "raw_metrics": raw_metrics,
            "safe_score": float(safe_score),
            "safe_metrics": safe_metrics,
            "alpha_mean": float(np.mean(alpha_values)) if alpha_values.size else 1.0,
            "alpha_p01": float(np.percentile(alpha_values, 1.0)) if alpha_values.size else 1.0,
            "alpha_p05": float(np.percentile(alpha_values, 5.0)) if alpha_values.size else 1.0,
        }

    def floor_deficit_summary(state: list[np.ndarray]) -> dict[str, float | int]:
        count = 0
        max_deficit = 0.0
        p95_values: list[np.ndarray] = []
        for pair in pairs:
            if not pair.active:
                continue
            ui, li = pair.upper_index, pair.lower_index
            gap = state[li] - state[ui]
            immutable = surfaces[ui].known_mask & surfaces[li].known_mask
            mutable = ~immutable
            floor_tol = max(settings.floor_abs_tolerance, settings.floor_relative_tolerance * max(pair.median, 1.0))
            mask = (gap < pair.floor - floor_tol) & mutable
            if np.any(mask):
                deficit = (pair.floor - gap[mask]).astype(np.float64)
                count += int(deficit.size)
                max_deficit = max(max_deficit, float(np.max(deficit)))
                p95_values.append(deficit)
        if p95_values:
            all_values = np.concatenate(p95_values)
            p95 = float(np.percentile(all_values, 95.0))
        else:
            p95 = 0.0
        return {"count": int(count), "max_deficit": float(max_deficit), "p95_deficit": float(p95)}

    before_score, before_metrics = _state_score(originals, originals, surfaces, pairs, pair_targets)
    current = [z.copy() for z in originals]
    raw_best_score = before_score
    raw_best_metrics = dict(before_metrics)
    safe_best_score = before_score
    safe_best_metrics = dict(before_metrics)
    safe_best_state = [z.copy() for z in originals]
    safe_best_alpha = np.ones_like(originals[0], dtype=np.float32)
    safe_best_iteration = 0
    safe_best_budget = 0.0
    safe_best_budget_trace: list[dict[str, Any]] = []
    total = settings.iterations

    for iteration in range(settings.iterations):
        _emit_progress(iteration, total, f"Графовая увязка: итерация {iteration + 1}/{total}", progress)
        current = solve_vertical_graph(current, iteration)
        delta_state = [(z - z0).astype(np.float32) for z, z0 in zip(current, originals)]
        current = topology_safe_from_delta(delta_state)

        raw_score, raw_metrics = _state_score(current, originals, surfaces, pairs, pair_targets)
        if raw_score + 1.0e-9 < raw_best_score:
            raw_best_score = raw_score
            raw_best_metrics = dict(raw_metrics)

        raw_soft_gain = 100.0 * (float(before_metrics["soft_anomalies"]) - float(raw_metrics["soft_anomalies"])) / max(float(before_metrics["soft_anomalies"]), 1.0)
        raw_extreme_gain = 100.0 * (float(before_metrics["extreme_thickness"]) - float(raw_metrics["extreme_thickness"])) / max(float(before_metrics["extreme_thickness"]), 1.0)
        raw_score_gain = 100.0 * (float(before_score) - float(raw_score)) / max(float(before_score), 1.0)
        topology_candidate_ok = (
            raw_metrics["crossings"] <= before_metrics["crossings"]
            and raw_metrics["floor_violations"] <= before_metrics["floor_violations"]
        )
        if topology_candidate_ok and raw_soft_gain >= 78.0 and raw_extreme_gain >= 65.0 and raw_score_gain >= 48.0:
            budget = 0.36
        elif topology_candidate_ok and (raw_soft_gain >= 45.0 or raw_extreme_gain >= 55.0 or raw_score_gain >= 42.0):
            budget = 0.318
        elif topology_candidate_ok and (raw_soft_gain >= 32.0 or raw_extreme_gain >= 40.0 or raw_score_gain >= 32.0):
            budget = 0.28
        elif topology_candidate_ok and (raw_soft_gain >= 20.0 or raw_extreme_gain >= 25.0 or raw_score_gain >= 22.0):
            budget = 0.24
        else:
            budget = 0.20
        budget = min(float(budget), float(settings.safety_p95_target_fraction), float(settings.max_p95_correction_fraction))

        gated, alpha = quantile_topology_gate(current, budget)
        safe_score, safe_metrics = _state_score(gated, originals, surfaces, pairs, pair_targets)
        limits_ok, _ = _corrections_within_limits(gated, originals, surfaces, settings)
        topology_ok = (
            safe_metrics["crossings"] <= before_metrics["crossings"]
            and safe_metrics["floor_violations"] <= before_metrics["floor_violations"]
        )
        improves_profile = (
            safe_metrics["extreme_thickness"] < before_metrics["extreme_thickness"]
            or safe_metrics["soft_anomalies"] < before_metrics["soft_anomalies"]
            or safe_metrics["coherence_error"] < before_metrics["coherence_error"]
        )
        budget_trace = [{
            "budget": float(budget),
            "raw_score_gain_percent": float(raw_score_gain),
            "raw_soft_anomaly_gain_percent": float(raw_soft_gain),
            "raw_extreme_gain_percent": float(raw_extreme_gain),
            "score": float(safe_score),
            "soft_anomalies": int(safe_metrics["soft_anomalies"]),
            "extreme_thickness": int(safe_metrics["extreme_thickness"]),
            "floor_violations": int(safe_metrics["floor_violations"]),
            "crossings": int(safe_metrics["crossings"]),
            "accepted": bool(limits_ok and topology_ok and improves_profile),
        }]
        _emit_log(
            f"Итерация {iteration + 1}: raw score={raw_score:.3f}, safe score={safe_score:.3f}, "
            f"adaptive budget={budget:.3f}, crossings={safe_metrics['crossings']}, floor={safe_metrics['floor_violations']}, "
            f"extreme={safe_metrics['extreme_thickness']}, anomalies={safe_metrics['soft_anomalies']}",
            log,
        )
        if (
            limits_ok
            and topology_ok
            and improves_profile
            and safe_score + 1.0e-9 < safe_best_score
        ):
            safe_best_score = safe_score
            safe_best_metrics = dict(safe_metrics)
            safe_best_state = [z.copy() for z in gated]
            safe_best_alpha = alpha.copy()
            safe_best_iteration = iteration + 1
            safe_best_budget = float(budget)
            safe_best_budget_trace = budget_trace

    _emit_progress(total, total, "Совместная графовая оптимизация завершена", progress)

    applied = safe_best_score + 1.0e-9 < before_score and safe_best_iteration > 0
    if applied:
        selected = safe_best_state
        final_score = safe_best_score
        final_metrics = safe_best_metrics
        alpha_values = safe_best_alpha[np.isfinite(safe_best_alpha)]
        alpha_mean = float(np.mean(alpha_values)) if alpha_values.size else 1.0
        alpha_percentiles = {
            "p01": float(np.percentile(alpha_values, 1.0)) if alpha_values.size else 1.0,
            "p05": float(np.percentile(alpha_values, 5.0)) if alpha_values.size else 1.0,
            "p50": float(np.percentile(alpha_values, 50.0)) if alpha_values.size else 1.0,
            "p95": float(np.percentile(alpha_values, 95.0)) if alpha_values.size else 1.0,
        }
        safety_reasons: list[str] = []
        _emit_log(
            f"Safety Gate принят на итерации {safe_best_iteration}: score {before_score:.3f} → {final_score:.3f}; "
            f"средний локальный коэффициент={alpha_mean:.3f}, P95-бюджет={safe_best_budget:.3f}",
            log,
        )
    else:
        selected = originals
        final_score = before_score
        final_metrics = before_metrics
        alpha_mean = 0.0
        alpha_percentiles = {"p01": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0}
        safety_reasons = ["ни одна безопасная графовая итерация не улучшила профиль межслойной согласованности"]
        _emit_log("Safety Gate не разрешил заменять поверхности этапа 1; сохранена исходная геометрия", log)

    closure_projection: dict[str, Any] = {"enabled": bool(settings.closure_projection_enabled), "applied": False}
    if applied and settings.closure_projection_enabled:
        closure_state, closure_projection = closure_gap_projection(selected)
        closure_score = float(closure_projection.get("safe_score", final_score))
        closure_metrics = closure_projection.get("safe_metrics", final_metrics)
        closure_topology_ok = (
            int(closure_metrics.get("crossings", 0)) <= int(before_metrics.get("crossings", 0))
            and int(closure_metrics.get("floor_violations", 0)) <= max(int(final_metrics.get("floor_violations", 0)), int(settings.closure_max_floor_violations))
        )
        closure_p95_ok = float(closure_metrics.get("max_normalized_p95_correction", 0.0)) <= float(settings.closure_p95_budget_fraction) + 1.0e-6
        if closure_topology_ok and closure_p95_ok and closure_score + 1.0e-9 < final_score:
            selected = closure_state
            final_score = closure_score
            final_metrics = dict(closure_metrics)
            closure_projection["applied"] = True
            closure_projection["improved_over_graph_score"] = float(safe_best_score - closure_score)
            _emit_log(
                f"Closure Projection принят: anomalies={final_metrics['soft_anomalies']}, "
                f"extreme={final_metrics['extreme_thickness']}, coherence={final_metrics['coherence_error']:.3f}, "
                f"P95={final_metrics['max_normalized_p95_correction']:.3f}",
                log,
            )
        else:
            closure_projection["applied"] = False
            _emit_log("Closure Projection не улучшил безопасный профиль; сохранён графовый результат", log)

    diagnostic_dir = os.environ.get("GEOSURFACE_DIAGNOSTIC_DIR")
    if diagnostic_dir:
        debug_path = Path(diagnostic_dir)
        debug_path.mkdir(parents=True, exist_ok=True)
        for i, (graph_z, closure_z) in enumerate(zip(safe_best_state, selected)):
            np.save(debug_path / f"{i:02d}_graph.npy", graph_z)
            np.save(debug_path / f"{i:02d}_closure.npy", closure_z)

    def spatial_check(state: list[np.ndarray]) -> dict[str, Any]:
        diagnostics: list[dict[str, Any]] = []
        checks: dict[str, bool] = {"stripe": True, "gradient": True, "roughness": True, "directional_energy": True}
        for i, surface in enumerate(surfaces):
            measures = measure_spatial_artifacts(originals[i], state[i], ~surface.known_mask, surface.robust_scale)
            diagnostics.append({"map": surface.title, "kind": "surface", **measures})
        # A gap may contain stripes that cancel in a particular individual horizon's statistics.
        for pair in pairs:
            if not pair.active:
                continue
            ui, li = pair.upper_index, pair.lower_index
            before_gap = originals[li] - originals[ui]
            after_gap = state[li] - state[ui]
            mutable = ~(surfaces[ui].known_mask & surfaces[li].known_mask)
            scale = max(float(pair.median), _robust_scale(before_gap))
            measures = measure_spatial_artifacts(before_gap, after_gap, mutable, scale)
            diagnostics.append({"map": f"{pair.upper_title} → {pair.lower_title}", "kind": "thickness", **measures})
        for row in diagnostics:
            # The absolute floor makes a ratio on a perfectly flat tile meaningful.
            checks["stripe"] &= row["stripe_ratio"] <= settings.spatial_max_stripe_ratio or row["new_directional_energy"] <= 0.0015
            checks["gradient"] &= row["gradient_artifact_area"] <= settings.spatial_max_gradient_artifact_area
            checks["roughness"] &= row["correction_roughness"] <= settings.spatial_max_correction_roughness
            checks["directional_energy"] &= row["new_directional_energy"] <= settings.spatial_max_new_directional_energy
        return {"passed": bool(all(checks.values())), "checks": {k: bool(v) for k, v in checks.items()}, "maps": diagnostics}

    spatial_initial = spatial_check(selected) if settings.spatial_guard_enabled else {"passed": False, "checks": {}, "maps": []}
    spatial_final = spatial_initial
    spatial_trials: list[dict[str, Any]] = []
    selected_repair: dict[str, Any] | None = None
    if applied and settings.spatial_guard_enabled and not spatial_initial["passed"]:
        _emit_log("Spatial Artifact Guard: проверяем сглаживание поля поправки ΔZ", log)
        def artifact_severity(diag: dict[str, Any]) -> float:
            thresholds = (settings.spatial_max_stripe_ratio, settings.spatial_max_gradient_artifact_area,
                          settings.spatial_max_correction_roughness, settings.spatial_max_new_directional_energy)
            keys = ("stripe_ratio", "gradient_artifact_area", "correction_roughness", "new_directional_energy")
            return float(sum(np.log1p(max(float(row[key]) / max(limit, 1.0e-9) - 1.0, 0.0))
                             for row in diag["maps"] for key, limit in zip(keys, thresholds)))

        initial_severity = artifact_severity(spatial_initial)
        best_state = None
        best_severity = float("inf")
        partial_state = None
        partial_severity = initial_severity
        for sigma, strength in ((1.5, 0.65), (3.0, 0.80), (6.0, 0.90), (10.0, 1.0), (16.0, 1.0)):
            for edge_floor in (0.30, 0.65):
                smoothed = [smooth_correction(z0, z, s.known_mask, barrier, sigma, strength, edge_floor)
                            for z0, z, s in zip(originals, selected, surfaces)]
                # A common scale keeps XY continuity. Per-cell alpha from the old
                # projection can recreate the very angular rays being removed.
                common_scale = 1.0
                for z0, z, surface in zip(originals, smoothed, surfaces):
                    delta = np.abs(z - z0)[~surface.known_mask]
                    if not delta.size:
                        continue
                    scale = max(surface.robust_scale, 1.0e-6)
                    common_scale = min(common_scale,
                        settings.closure_p95_budget_fraction * scale / max(float(np.percentile(delta, 95)), 1.0e-9),
                        settings.safety_max_single_target_fraction * scale / max(float(np.max(delta)), 1.0e-9))
                raw = _trial_from_factor(originals, smoothed, surfaces, common_scale)
                variants = [("smooth", raw)]
                # The topology projection is a fallback if smoothing would break a hard relation.
                raw_score, raw_metrics = _state_score(raw, originals, surfaces, pairs, pair_targets)
                if raw_metrics["crossings"] or raw_metrics["floor_violations"] > settings.closure_max_floor_violations:
                    projected = topology_safe_from_delta([(z - z0).astype(np.float32) for z, z0 in zip(raw, originals)])
                    variants.append(("topology_projection", projected))
                for variant, repaired in variants:
                    score, metrics = _state_score(repaired, originals, surfaces, pairs, pair_targets)
                    spatial = spatial_check(repaired)
                    max_correction_ok = all(
                        _correction_stats(z0, z, s.known_mask, s.robust_scale)["max_correction"]
                        <= settings.safety_max_single_target_fraction * max(s.robust_scale, 1.0e-6) + 1.0e-4
                        for z0, z, s in zip(originals, repaired, surfaces))
                    known_preserved = all(s.known_values is None or np.array_equal(z[s.known_mask], s.known_values[s.known_mask]) for z, s in zip(repaired, surfaces))
                    checks = _spatial_candidate_numeric_checks(metrics, before_metrics, score, before_score,
                                                                max_correction_ok, known_preserved, settings)
                    numeric_ok = all(checks.values())
                    severity = artifact_severity(spatial)
                    trial = {"sigma": sigma, "strength": strength, "edge_floor": edge_floor,
                             "variant": variant, "common_scale": float(common_scale),
                             "numeric_ok": bool(numeric_ok), "numeric_checks": {k: bool(v) for k, v in checks.items()},
                             "metrics": metrics, "spatial_ok": spatial["passed"],
                             "score": float(score), "checks": spatial["checks"], "artifact_severity": severity}
                    spatial_trials.append(trial)
                    if numeric_ok and spatial["passed"] and severity < best_severity:
                        best_state, best_severity, best_score, best_metrics, best_spatial = repaired, severity, score, metrics, spatial
                        best_trial = trial
                    if numeric_ok and severity < partial_severity:
                        partial_state, partial_severity, partial_score, partial_metrics, partial_spatial = (
                            repaired, severity, score, metrics, spatial)
                        partial_trial = trial
        if best_state is not None:
            selected, final_score, final_metrics, spatial_final = best_state, best_score, best_metrics, best_spatial
            selected_repair = best_trial
            _emit_log("Spatial Artifact Guard: принята поправка с повторной проверкой межслойной геометрии", log)
        elif partial_state is not None and partial_severity <= 0.99 * initial_severity:
            selected, final_score, final_metrics, spatial_final = partial_state, partial_score, partial_metrics, partial_spatial
            selected_repair = partial_trial
            _emit_log("Spatial Artifact Guard: артефакты уменьшены, но пороги не пройдены; статус NEEDS_REVIEW", log)
        else:
            _emit_log("Spatial Artifact Guard: безопасное исправление не найдено; требуется проверка карт", log)

        if not spatial_final["passed"]:
            graph_spatial = spatial_check(safe_best_state)
            graph_score, graph_metrics = _state_score(safe_best_state, originals, surfaces, pairs, pair_targets)
            graph_hard_ok = (graph_metrics["crossings"] == 0
                             and graph_metrics["floor_violations"] <= settings.closure_max_floor_violations
                             and graph_metrics["max_normalized_p95_correction"] <= settings.closure_p95_budget_fraction + 1.0e-4
                             and graph_score < before_score)
            if graph_hard_ok and graph_spatial["passed"]:
                selected = [z.copy() for z in safe_best_state]
                final_score, final_metrics, spatial_final = graph_score, graph_metrics, graph_spatial
                selected_repair = {"variant": "graph_before_closure", "numeric_score": float(graph_score),
                                   "spatial_ok": True}
                closure_projection["applied"] = False
                _emit_log("Сохранён графовый результат до Closure Projection: пространственные проверки пройдены", log)
            else:
                # A failed spatial gate must not publish a known-artifact map as
                # the default aligned output. Retain the diagnostic trace.
                selected = [z.copy() for z in originals]
                final_score, final_metrics = before_score, before_metrics
                spatial_final = spatial_check(selected)
                selected_repair = {"variant": "stage1_safe_fallback", "numeric_only_rejected": True}
                applied = False
                closure_projection["applied"] = False
                safety_reasons.append("пространственная увязка не прошла проверку; итоговые карты сохранены на уровне Stage 1")
                _emit_log("Пространственная увязка отклонена; выходные GRD совпадают с Stage 1", log)

    spatial_guard = {
        "enabled": bool(settings.spatial_guard_enabled), "passed": bool(spatial_final["passed"]),
        "before_repair": spatial_initial, "after_repair": spatial_final, "trials": spatial_trials,
        "selected_repair": selected_repair,
        "thresholds": {"stripe_ratio": settings.spatial_max_stripe_ratio,
                       "gradient_artifact_area": settings.spatial_max_gradient_artifact_area,
                       "correction_roughness": settings.spatial_max_correction_roughness,
                       "new_directional_energy": settings.spatial_max_new_directional_energy},
    }

    def reduction_percent(before_value: float, after_value: float) -> float:
        if before_value <= 0.0:
            return 100.0 if after_value <= 0.0 else 0.0
        return float(100.0 * (before_value - after_value) / before_value)

    improvement = {
        "score_percent": reduction_percent(float(before_score), float(final_score)),
        "floor_violations_percent": reduction_percent(float(before_metrics["floor_violations"]), float(final_metrics["floor_violations"])),
        "extreme_thickness_percent": reduction_percent(float(before_metrics["extreme_thickness"]), float(final_metrics["extreme_thickness"])),
        "soft_anomalies_percent": reduction_percent(float(before_metrics["soft_anomalies"]), float(final_metrics["soft_anomalies"])),
        "coherence_error_percent": reduction_percent(float(before_metrics["coherence_error"]), float(final_metrics["coherence_error"])),
    }

    floor_summary = floor_deficit_summary(selected)
    interval_closure: list[dict[str, Any]] = []
    interval_soft_ok = True
    interval_extreme_ok = True
    for pindex, pair in enumerate(pairs):
        if not pair.active:
            continue
        cb = _pair_counts(originals[pair.upper_index], originals[pair.lower_index], pair, surfaces[pair.upper_index].known_mask, surfaces[pair.lower_index].known_mask, pair_targets.get(pindex))
        ca = _pair_counts(selected[pair.upper_index], selected[pair.lower_index], pair, surfaces[pair.upper_index].known_mask, surfaces[pair.lower_index].known_mask, pair_targets.get(pindex))
        soft_before = int(cb.get("soft_anomalies", 0))
        soft_after = int(ca.get("soft_anomalies", 0))
        soft_reduction = reduction_percent(float(soft_before), float(soft_after)) if soft_before > 0 else 100.0
        mutable_cells = int(np.count_nonzero(~(surfaces[pair.upper_index].known_mask & surfaces[pair.lower_index].known_mask)))
        extreme_fraction = float(ca.get("extreme_thickness", 0)) / max(float(mutable_cells), 1.0)
        pair_soft_ok = soft_reduction >= float(settings.closure_min_interval_soft_reduction_percent)
        pair_extreme_ok = extreme_fraction <= float(settings.closure_max_interval_extreme_fraction)
        interval_soft_ok = interval_soft_ok and pair_soft_ok
        interval_extreme_ok = interval_extreme_ok and pair_extreme_ok
        interval_closure.append({
            "upper": pair.upper_title,
            "lower": pair.lower_title,
            "soft_reduction_percent": float(soft_reduction),
            "extreme_fraction": float(extreme_fraction),
            "soft_ok": bool(pair_soft_ok),
            "extreme_ok": bool(pair_extreme_ok),
        })

    known_preserved = True
    for z, surface in zip(selected, surfaces):
        if surface.known_values is not None and surface.known_mask.any():
            if np.any(z[surface.known_mask] != surface.known_values[surface.known_mask]):
                known_preserved = False
                break
    closure_checks = {
        "alignment_applied": bool(applied),
        "zero_crossings": int(final_metrics.get("crossings", 0)) == 0,
        "known_cells_preserved": bool(known_preserved),
        "soft_anomalies_reduction": float(improvement["soft_anomalies_percent"]) >= float(settings.closure_min_soft_reduction_percent),
        "extreme_thickness_reduction": float(improvement["extreme_thickness_percent"]) >= float(settings.closure_min_extreme_reduction_percent),
        "score_reduction": float(improvement["score_percent"]) >= float(settings.closure_min_score_reduction_percent),
        "coherence_error": float(final_metrics.get("coherence_error", 0.0)) <= float(settings.closure_max_coherence_error),
        "floor_violations": int(final_metrics.get("floor_violations", 0)) <= int(settings.closure_max_floor_violations),
        "floor_deficit": float(floor_summary["max_deficit"]) <= float(settings.closure_max_floor_deficit),
        "p95_correction_budget": float(final_metrics.get("max_normalized_p95_correction", 0.0)) <= float(settings.closure_p95_budget_fraction) + 1.0e-6,
        "each_interval_soft": bool(interval_soft_ok),
        "each_interval_extreme": bool(interval_extreme_ok),
        "spatial_artifacts": bool(spatial_guard["passed"]),
    }
    closure_gate = {
        "passed": bool(all(closure_checks.values())),
        "status": "READY_FOR_STAGE_3" if all(closure_checks.values()) else "NEEDS_REVIEW",
        "checks": closure_checks,
        "thresholds": {
            "soft_reduction_percent": float(settings.closure_min_soft_reduction_percent),
            "extreme_reduction_percent": float(settings.closure_min_extreme_reduction_percent),
            "score_reduction_percent": float(settings.closure_min_score_reduction_percent),
            "max_coherence_error": float(settings.closure_max_coherence_error),
            "max_floor_violations": int(settings.closure_max_floor_violations),
            "max_floor_deficit": float(settings.closure_max_floor_deficit),
            "max_normalized_p95_correction": float(settings.closure_p95_budget_fraction),
            "min_interval_soft_reduction_percent": float(settings.closure_min_interval_soft_reduction_percent),
            "max_interval_extreme_fraction": float(settings.closure_max_interval_extreme_fraction),
            "spatial_stripe_ratio": float(settings.spatial_max_stripe_ratio),
            "spatial_gradient_artifact_area": float(settings.spatial_max_gradient_artifact_area),
            "spatial_correction_roughness": float(settings.spatial_max_correction_roughness),
            "spatial_new_directional_energy": float(settings.spatial_max_new_directional_energy),
        },
        "floor_deficit": floor_summary,
        "intervals": interval_closure,
        "spatial_artifacts": spatial_guard,
    }

    return selected, {
        "applied": bool(applied),
        "before_score": float(before_score),
        "candidate_score": float(raw_best_score),
        "best_score": float(final_score),
        "shrink_factor": float(alpha_mean),
        "safety_alpha_mean": float(alpha_mean),
        "safety_alpha_percentiles": alpha_percentiles,
        "selected_iteration": int(safe_best_iteration),
        "selected_p95_budget_fraction": float(safe_best_budget),
        "selected_budget_trace": safe_best_budget_trace,
        "before": before_metrics,
        "after": final_metrics,
        "candidate_after": raw_best_metrics,
        "improvement": improvement,
        "safety_reasons": safety_reasons,
        "closure_projection": closure_projection,
        "closure_gate": closure_gate,
        "spatial_guard": spatial_guard,
        "barrier_quantile": settings.barrier_quantile,
        "optimizer": "vertical_graph_plus_regional_gap_context_spatial_guard_v10",
        "graph_solver": "chunked_tridiagonal_weighted_least_squares+gap_space_projection",
        "safety_gate_mode": "adaptive_multibudget_common_xy_projection+closure_budget+spatial_guard",
        "deterministic": True,
        "stage1_maps_overwritten": False,
    }, pair_targets

def _downsample_for_plot(array: np.ndarray, max_dim: int = 900) -> np.ndarray:
    arr = np.asarray(array)
    ny, nx = arr.shape
    stride = max(1, int(math.ceil(max(ny, nx) / max_dim)))
    return arr[::stride, ::stride]


def _save_surface_preview(path: Path, title: str, before: np.ndarray, after: np.ndarray, correction: np.ndarray, confidence: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = _downsample_for_plot(before)
    a = _downsample_for_plot(after)
    d = _downsample_for_plot(correction)
    c = _downsample_for_plot(confidence)
    finite = np.concatenate([b[np.isfinite(b)].ravel(), a[np.isfinite(a)].ravel()])
    if finite.size:
        vmin, vmax = [float(v) for v in np.percentile(finite, [2.0, 98.0])]
    else:
        vmin, vmax = 0.0, 1.0
    changed=np.abs(correction)[np.abs(correction)>1e-6]
    lim = _finite_percentile(changed,99.0,1.0)
    lim = max(lim,1e-6)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), constrained_layout=True)
    im0 = axes[0].imshow(b, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_title("Этап 1")
    axes[1].imshow(a, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_title("После увязки")
    im2 = axes[2].imshow(d, cmap="coolwarm", vmin=-lim, vmax=lim)
    axes[2].set_title("Коррекция")
    im3 = axes[3].imshow(c, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[3].set_title("Доверие")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=13)
    fig.colorbar(im0, ax=axes[:2], shrink=0.78, label="Значение поверхности")
    fig.colorbar(im2, ax=axes[2], shrink=0.78, label="Поправка")
    fig.colorbar(im3, ax=axes[3], shrink=0.78, label="Confidence")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _save_pair_preview(path: Path, title: str, before_gap: np.ndarray, after_gap: np.ndarray, floor: float, ceiling: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b = _downsample_for_plot(before_gap)
    a = _downsample_for_plot(after_gap)
    d = a - b
    finite = np.concatenate([b[np.isfinite(b)].ravel(), a[np.isfinite(a)].ravel()])
    if finite.size:
        vmin, vmax = [float(v) for v in np.percentile(finite, [2.0, 98.0])]
    else:
        vmin, vmax = 0.0, 1.0
    full_delta=after_gap.astype(np.float64)-before_gap
    lim = _finite_percentile(np.abs(full_delta)[np.abs(full_delta)>1e-6], 99.0, 1.0)
    lim = max(lim, 1.0e-6)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), constrained_layout=True)
    im0 = axes[0].imshow(b, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_title("Мощность до")
    axes[1].imshow(a, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_title("Мощность после")
    im2 = axes[2].imshow(d, cmap="coolwarm", vmin=-lim, vmax=lim)
    axes[2].set_title("Изменение мощности")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{title}\nДопустимый диапазон: {floor:.3f} … {ceiling:.3f}", fontsize=12)
    fig.colorbar(im0, ax=axes[:2], shrink=0.78)
    fig.colorbar(im2, ax=axes[2], shrink=0.78)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _html(report: dict[str, Any]) -> str:
    if report.get('schema') == 'geosurface.surface_alignment.v18':
        from .alignment_report import render_report
        return render_report(report)
    surface_rows = []
    for row in report.get("surfaces", []):
        surface_rows.append(
            "<tr>"
            f"<td>{row['order']}</td><td>{row['title']}</td><td>{row['changed_cells']}</td>"
            f"<td>{row['p95_correction']:.3f}</td><td>{row['max_correction']:.3f}</td>"
            f"<td>{row['known_cells_changed']}</td><td><a href='{row['preview_rel']}'>открыть</a></td>"
            "</tr>"
        )
    pair_rows = []
    for row in report.get("intervals", []):
        pair_rows.append(
            "<tr>"
            f"<td>{row['upper']} → {row['lower']}</td><td>{'да' if row['active'] else 'нет'}</td>"
            f"<td>{row['crossings_before']}</td><td>{row['crossings_after']}</td>"
            f"<td>{row['extreme_before']}</td><td>{row['extreme_after']}</td>"
            f"<td>{row.get('soft_anomalies_before', 0)}</td><td>{row.get('soft_anomalies_after', 0)}</td>"
            f"<td>{row['median_thickness']:.3f}</td><td><a href='{row['preview_rel']}'>открыть</a></td>"
            "</tr>"
        )
    applied = report.get("alignment", {}).get("applied")
    closure_gate = report.get("alignment", {}).get("closure_gate", {})
    spatial = report.get("alignment", {}).get("spatial_guard", {})
    spatial_rows = "".join(
        "<tr>" + f"<td>{row['map']}</td><td>{row['stripe_ratio']:.3f}</td>"
        + f"<td>{100 * row['gradient_artifact_area']:.2f}%</td>"
        + f"<td>{row['correction_roughness']:.3f}</td>"
        + f"<td>{row['new_directional_energy']:.4f}</td></tr>"
        for row in spatial.get("after_repair", {}).get("maps", [])
    )
    plateau_rows = "".join(
        f"<tr><td>{row['upper']} → {row['lower']}</td>"
        f"<td>{100*row['constant_floor_fraction']:.2f}%</td>"
        f"<td>{100*row['adaptive_bound_fraction']:.2f}%</td></tr>"
        for row in report.get("alignment", {}).get("floor_plateaus", [])
    )
    spatial_status = "пройден" if spatial.get("passed") else "требуется проверка"
    no_alignment_required=report.get('alignment',{}).get('no_alignment_required',False)
    if no_alignment_required:
        status='УВЯЗКА НЕ ТРЕБУЕТСЯ: в исходной пачке нет жёстких межслойных нарушений. Геологическая проверка остаётся необходимой.'
    elif closure_gate.get("hard_repair_passed"):
        status = "Локальная коррекция жёстких нарушений принята; геологическая проверка текстуры Stage 1 ещё требуется"
    elif closure_gate.get("passed"):
        status = "Увязка принята; критерии завершения этапа 2 выполнены"
    else:
        status = ("Требуется проверка: критерии завершения этапа 2 не выполнены" if applied else
                  "УВЯЗКА ОТКЛОНЕНА: результат Stage 2 не получен. Карты «после» — копии Stage 1.")
    attempted = report.get("alignment", {}).get("candidate_diagnostics", {})
    attempted_metrics = attempted.get("before_rollback", {})
    attempted_block = ""
    if not applied and not no_alignment_required:
        trials_html = "".join(
            f"<tr><td>{row['variant']}</td><td>{row['crossings']}</td>"
            f"<td>{row['extreme_thickness']}</td><td>{', '.join(row['reasons']) or 'пройдено'}</td></tr>"
            for row in attempted.get("trials", []))
        attempted_block = (
            "<div class='card'><h2>Почему результата нет</h2>"
            f"<p>Первый кандидат: пересечения {attempted_metrics.get('crossings', '—')}; "
            f"экстремумы {attempted_metrics.get('extreme_thickness', '—')}. "
            "Указанные ниже поправки были отклонены, а не опубликованы.</p>"
            "<table><thead><tr><th>Вариант</th><th>Пересечения</th>"
            "<th>Экстремумы</th><th>Причина отказа</th></tr></thead>"
            f"<tbody>{trials_html}</tbody></table></div>")
    return f"""<!doctype html>
<html lang='ru'><head><meta charset='utf-8'><title>GeoSurface — этап 2</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:28px;color:#18342f;background:#f3f5f4}}.card{{background:white;padding:18px 22px;margin-bottom:18px;border-radius:8px}}table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #dce4e1;padding:8px;text-align:left}}th{{color:#0D3A35}}h1,h2{{color:#0D3A35}}.ok{{font-weight:700}}</style></head>
<body><h1>GeoSurface — этап 2: совместная увязка поверхностей</h1>
<div class='card'><div class='ok'>{status}</div><p>Исходные GRD этапа 1 не изменяются. Известные исходные ячейки фиксируются жёстко.</p>
<p>Пересечения: {report['alignment']['before']['crossings']} → {report['alignment']['after']['crossings']}. Нарушения минимальной мощности: {report['alignment']['before']['floor_violations']} → {report['alignment']['after']['floor_violations']}. Локальные межслойные аномалии: {report['alignment']['before'].get('soft_anomalies', 0)} → {report['alignment']['after'].get('soft_anomalies', 0)} ({report['alignment'].get('improvement', {}).get('soft_anomalies_percent', 0.0):.1f}% улучшения). Экстремальные мощности: {report['alignment']['before'].get('extreme_thickness', 0)} → {report['alignment']['after'].get('extreme_thickness', 0)} ({report['alignment'].get('improvement', {}).get('extreme_thickness_percent', 0.0):.1f}% улучшения). Общий профиль согласованности: {report['alignment'].get('improvement', {}).get('score_percent', 0.0):.1f}% улучшения.</p></div>
{attempted_block}
<div class='card'><h2>Пространственные артефакты: {spatial_status}</h2><p>Показатели рассчитаны отдельно для горизонтов и межслойных мощностей. Старая «мягкая аномалия» сравнивает поверхность со сглаженным ориентиром; этот показатель приведён для диагностики, но не служит целью локальной коррекции. Существующая текстура Stage 1 требует отдельной геологической проверки.</p><table><thead><tr><th>Карта</th><th>Отношение направленной энергии</th><th>Область новых градиентов</th><th>Шероховатость поправки</th><th>Новая направленная энергия</th></tr></thead><tbody>{spatial_rows}</tbody></table></div>
<div class='card'><h2>Контроль плоской мощности</h2><table><thead><tr><th>Интервал</th><th>Площадь у постоянного минимума</th><th>Площадь у адаптивной границы</th></tr></thead><tbody>{plateau_rows}</tbody></table></div>
<div class='card'><h2>Поверхности</h2><table><thead><tr><th>№</th><th>Поверхность</th><th>Изменено ячеек</th><th>P95 поправки</th><th>Макс. поправка</th><th>Известных изменено</th><th>Диагностика</th></tr></thead><tbody>{''.join(surface_rows)}</tbody></table></div>
<div class='card'><h2>Интервалы между слоями</h2><table><thead><tr><th>Интервал</th><th>Активен</th><th>Пересечения до</th><th>После</th><th>Экстремумы до</th><th>После</th><th>Локальные аномалии до</th><th>После</th><th>Медиана мощности</th><th>Диагностика</th></tr></thead><tbody>{''.join(pair_rows)}</tbody></table></div>
</body></html>"""


def run_alignment(stage1_dir: str | Path, output_dir: str | Path | None = None, order_ids: list[str] | None = None, settings: AlignmentSettings | None = None, progress: ProgressCallback | None = None, log: LogCallback | None = None) -> dict[str, Any]:
    started = time.time()
    settings = settings or AlignmentSettings()
    stage1 = Path(stage1_dir).expanduser().resolve()
    surfaces, stage1_report = _load_surfaces(stage1, order_ids=order_ids)
    acceptance = stage1_report.get("spatial_acceptance", {})
    if acceptance.get("ready_for_stage_2") is not True and not settings.reference_reviewed:
        raise ValueError(f"Stage 1 заблокирован: {acceptance.get('reason', 'missing spatial acceptance')}; см. quality_report.json")
    pairs = _build_pair_models(surfaces, settings, stage1_report)
    topology = _preflight_pair_topology(surfaces, pairs)
    if not topology["passed"]:
        raise ValueError(f"Stage 1 непригоден для локальной увязки: "
                         f"{100*topology['crossing_fraction']:.2f}% ячеек интервалов пересечены. "
                         "Нужен новый прогноз Stage 1; исправление всей карты создало бы артефакты.")
    root = Path(output_dir).expanduser().resolve() if output_dir else (stage1.parent / "Этап_2_Увязка")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = root / f"Alignment_{stamp}"
    maps_dir = run_dir / "maps_aligned"
    corrections_dir = run_dir / "corrections"
    confidence_dir = run_dir / "confidence"
    thickness_before_dir = run_dir / "thickness_before"
    thickness_after_dir = run_dir / "thickness_after"
    previews_dir = run_dir / "previews"
    for folder in (maps_dir, corrections_dir, confidence_dir, thickness_before_dir, thickness_after_dir, previews_dir):
        folder.mkdir(parents=True, exist_ok=True)

    total_steps = 4 + len(surfaces) + len(pairs)
    _emit_progress(0, total_steps, "Загружены результаты этапа 1", progress)
    _emit_log(f"Поверхностей: {len(surfaces)}; исходный каталог: {stage1}", log)
    active = sum(1 for p in pairs if p.active)
    _emit_log(f"Межслойных интервалов: {len(pairs)}; активных ограничений: {active}", log)
    _emit_progress(1, total_steps, "Построены межслойные ограничения", progress)

    before = [s.values.copy() for s in surfaces]
    aligned, alignment_diag, pair_targets = _align_arrays(surfaces, pairs, settings, progress=lambda d, t, m: _emit_progress(1 + int(round(2 * d / max(t, 1))), total_steps, m, progress), log=log)
    from .seam_guard import stack_metrics
    alignment_diag['absolute_interface_guard']=stack_metrics(aligned,surfaces,pairs)
    _emit_progress(3, total_steps, "Проверен Safety Gate", progress)

    surface_rows: list[dict[str, Any]] = []
    for index, (surface, z0, z1) in enumerate(zip(surfaces, before, aligned), 1):
        correction = (z1 - z0).astype(np.float32)
        map_path = maps_dir / f"{index:02d}_{surface.surface_id}_aligned.grd"
        correction_path = corrections_dir / f"{index:02d}_{surface.surface_id}_correction.grd"
        confidence_path = confidence_dir / f"{index:02d}_{surface.surface_id}_confidence.grd"
        preview_path = previews_dir / f"{index:02d}_{surface.surface_id}.png"
        write_grd(map_path, surface.header, z1)
        if settings.export_diagnostic_grids:
            write_grd(correction_path, surface.header, correction)
            write_grd(confidence_path, surface.header, surface.confidence)
        _save_surface_preview(preview_path, surface.title, z0, z1, correction, surface.confidence)
        stats = _correction_stats(z0, z1, surface.known_mask, surface.robust_scale)
        known_changed = 0
        if surface.known_values is not None and surface.known_mask.any():
            known_changed = int(np.count_nonzero(z1[surface.known_mask] != surface.known_values[surface.known_mask]))
        surface_rows.append({
            "order": index,
            "surface_id": surface.surface_id,
            "title": surface.title,
            "stage1_map": str(surface.completed_path),
            "aligned_map": str(map_path),
            "correction_map": str(correction_path) if settings.export_diagnostic_grids else None,
            "confidence_map": str(confidence_path) if settings.export_diagnostic_grids else None,
            "preview": str(preview_path),
            "preview_rel": os.path.relpath(preview_path, run_dir).replace("\\", "/"),
            "known_cells": int(np.count_nonzero(surface.known_mask)),
            "known_cells_changed": known_changed,
            **stats,
        })
        _emit_progress(3+index,total_steps,f"Сохранена поверхность {index}/{len(surfaces)}",progress)

    interval_rows: list[dict[str, Any]] = []
    for index, pair in enumerate(pairs, 1):
        upper = surfaces[pair.upper_index]
        lower = surfaces[pair.lower_index]
        gap0 = before[pair.lower_index] - before[pair.upper_index]
        gap1 = aligned[pair.lower_index] - aligned[pair.upper_index]
        before_path = thickness_before_dir / f"{index:02d}_{upper.surface_id}__{lower.surface_id}.grd"
        after_path = thickness_after_dir / f"{index:02d}_{upper.surface_id}__{lower.surface_id}.grd"
        preview_path = previews_dir / f"interval_{index:02d}_{upper.surface_id}__{lower.surface_id}.png"
        if settings.export_diagnostic_grids:
            write_grd(before_path, upper.header, gap0)
            write_grd(after_path, upper.header, gap1)
        _save_pair_preview(preview_path, f"{upper.title} → {lower.title}", gap0, gap1, pair.floor, pair.ceiling)
        zoom_rel=None
        changed=np.abs(gap1.astype(np.float64)-gap0)>1e-6
        if changed.any():
            yy,xx=np.nonzero(changed)
            crop=(slice(max(int(yy.min())-8,0),min(int(yy.max())+9,gap0.shape[0])),
                  slice(max(int(xx.min())-8,0),min(int(xx.max())+9,gap0.shape[1])))
            if max(crop[0].stop-crop[0].start,crop[1].stop-crop[1].start)<=256:
                zoom_path=preview_path.with_name(preview_path.stem+'_zoom.png')
                _save_pair_preview(zoom_path,f"Локальная коррекция: {upper.title} → {lower.title}",
                    gap0[crop],gap1[crop],pair.floor,pair.ceiling)
                zoom_rel=os.path.relpath(zoom_path,run_dir).replace('\\','/')
        target_info = pair_targets.get(index - 1)
        cb = _pair_counts(before[pair.upper_index], before[pair.lower_index], pair, upper.known_mask, lower.known_mask, target_info)
        ca = _pair_counts(aligned[pair.upper_index], aligned[pair.lower_index], pair, upper.known_mask, lower.known_mask, target_info)
        if settings.final_acceptance_enabled:
            from .local_stack_alignment import interval_metrics
            cb.update(interval_metrics(before,surfaces,[pair])[0])
            ca.update(interval_metrics(aligned,surfaces,[pair])[0])
        interval_rows.append({
            "order": index,
            "upper": upper.title,
            "lower": lower.title,
            "upper_id": upper.surface_id,
            "lower_id": lower.surface_id,
            "active": pair.active,
            "relation_source": pair.source,
            "positive_fraction": pair.positive_fraction,
            "reference_cells": pair.reference_cells,
            "floor": pair.floor,
            "q05": pair.q05,
            "median_thickness": pair.median,
            "q95": pair.q95,
            "ceiling": pair.ceiling,
            "statistical_ceiling": pair.statistical_ceiling,
            "bounds_authority": pair.bounds_authority,
            "statistical_extremes_before":int(np.count_nonzero((gap0>pair.statistical_ceiling)&~(upper.known_mask&lower.known_mask))) if pair.statistical_ceiling is not None else None,
            "statistical_extremes_after":int(np.count_nonzero((gap1>pair.statistical_ceiling)&~(upper.known_mask&lower.known_mask))) if pair.statistical_ceiling is not None else None,
            "crossings_before": cb["crossings"],
            "crossings_after": ca["crossings"],
            "floor_violations_before": cb["floor_violations"],
            "floor_violations_after": ca["floor_violations"],
            "extreme_before": cb["extreme_thickness"],
            "extreme_after": ca["extreme_thickness"],
            "hard_anchor_conflicts": ca["hard_anchor_conflicts"],
            "soft_anomalies_before": int(cb.get("soft_anomalies", 0)),
            "soft_anomalies_after": int(ca.get("soft_anomalies", 0)),
            "coherence_error_before": float(cb.get("coherence_error", 0.0)),
            "coherence_error_after": float(ca.get("coherence_error", 0.0)),
            "target_source": target_info.source if target_info is not None else None,
            "target_reference_cells": target_info.reference_cells if target_info is not None else 0,
            "target_tolerance": target_info.soft_tolerance if target_info is not None else 0.0,
            "thickness_before": str(before_path) if settings.export_diagnostic_grids else None,
            "thickness_after": str(after_path) if settings.export_diagnostic_grids else None,
            "preview": str(preview_path),
            "preview_rel": os.path.relpath(preview_path, run_dir).replace("\\", "/"),
            "preview_zoom_rel": zoom_rel,
        })
        _emit_progress(3+len(surfaces)+index,total_steps,f"Проверен интервал {index}/{len(pairs)}",progress)

    _emit_progress(total_steps-1, total_steps, "Сохранены карты и диагностика", progress)
    report = {
        "schema": "geosurface.surface_alignment.v20",
        "engine_build": ENGINE_BUILD,
        "stage": 2,
        "method": alignment_diag.get('optimizer'),
        "final_status": alignment_diag['closure_gate']['status'],
        "stage1_dir": str(stage1),
        "stage1_report": str(stage1 / "quality_report.json"),
        "stage1_engine_build": stage1_report.get("engine_build"),
        "output_dir": str(run_dir),
        "elapsed_seconds": time.time() - started,
        "settings": asdict(settings),
        "order": [s.surface_id for s in surfaces],
        "order_titles": [s.title for s in surfaces],
        "alignment": alignment_diag,
        "surfaces": surface_rows,
        "intervals": interval_rows,
        "invariants": {
            "stage1_files_modified": False,
            "known_cells_preserved": all(row["known_cells_changed"] == 0 for row in surface_rows),
            "separate_output_directory": True,
            "uses_previous_run_history": False,
        },
    }

    if settings.verify_export_readback:
        checked=[]
        for surface,z,row in zip(surfaces,aligned,surface_rows):
            h,readback=read_grd(row['aligned_map'])
            if not headers_equal(h,surface.header) or not np.array_equal(readback,z,equal_nan=True):
                raise ValueError('Ошибка проверки сохранённой GRD: '+surface.title)
            checked.append(readback)
        from .local_stack_alignment import interval_metrics
        report['export_readback']={'passed':True,'identical_arrays':True,
            'interval_counts':interval_metrics(checked,surfaces,pairs),
            'known_changed':sum(int(np.count_nonzero(z[s.known_mask]!=s.known_values[s.known_mask]))
                for z,s in zip(checked,surfaces) if s.known_values is not None)}
        alignment_diag['closure_gate']['checks']['export_readback_verified']=True
    else:
        report['export_readback']={'passed':False,'reason':'disabled_by_configuration'}
        alignment_diag['closure_gate']['passed']=False
        alignment_diag['closure_gate']['status']='BLOCKED_STAGE_2'
        alignment_diag['closure_gate']['checks']['export_readback_verified']=False
        report['final_status']='BLOCKED_STAGE_2'

    # Keep original fixed samples with the result, so moving the folder never
    # silently turns immutable cells into forecast cells on the next run.
    source_dir=run_dir/'source';source_dir.mkdir(exist_ok=True)
    next_report=json.loads(json.dumps(stage1_report))
    by_id={row['surface_id']:row for row in stage1_report.get('surfaces',[]) if row.get('surface_id')}
    next_rows=[]
    for i,(surface,row) in enumerate(zip(surfaces,surface_rows),1):
        source_name=f'{i:02d}_{surface.surface_id}_source.grd'
        if surface.known_values is not None:
            if surface.source_path and surface.source_path.is_file():
                shutil.copy2(surface.source_path,source_dir/source_name)
            else:
                write_grd(source_dir/source_name,surface.header,surface.known_values)
        row['source']='source/'+source_name if surface.known_values is not None else None
        nxt=dict(by_id.get(surface.surface_id,{}))
        nxt.update(surface_id=surface.surface_id,title=surface.title,
            source=row['source'],completed_map=os.path.relpath(row['aligned_map'],run_dir).replace('\\','/'),
            uncertainty_map=None,known_cells=int(surface.known_mask.sum()),
            known_cells_preserved=row['known_cells_changed']==0)
        next_rows.append(nxt)
    next_report.update(surfaces=next_rows,output_dir='.',report_html='index.html',
        target_grid=surfaces[0].header.to_dict(),
        interval_previews=[row['preview_rel'] for row in interval_rows],
        parent_stage=2,validation_scope='Stage 1 held-out forecasts; not re-estimated by Stage 2',
        spatial_acceptance={'ready_for_stage_2':bool(alignment_diag['closure_gate']['passed']),
            'reason':alignment_diag['closure_gate']['status']},
        final_status=alignment_diag['closure_gate']['status'])
    next_report['stratigraphy']={'inferred_order':list(range(len(surfaces))),
        'relations':[dict(active=p.active,upper=p.upper_title,lower=p.lower_title,
            gap_floor=p.floor,gap_ceiling=p.ceiling,median_gap=p.median,
            positive_fraction=p.positive_fraction,bounds_authority=p.bounds_authority) for p in pairs]}
    (run_dir/'quality_report.json').write_text(json.dumps(next_report,ensure_ascii=False,indent=2),encoding='utf-8')
    report['elapsed_seconds']=time.time()-started

    json_path = run_dir / "alignment_report.json"
    surface_csv = run_dir / "surface_alignment_report.csv"
    interval_csv = run_dir / "interval_alignment_report.csv"
    html_path = run_dir / "index.html"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with surface_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["order", "surface_id", "title", "known_cells", "known_cells_changed", "changed_cells", "mae_correction", "rmse_correction", "p80_correction", "p95_correction", "max_correction", "bias_correction", "normalized_p95_correction", "aligned_map", "correction_map", "confidence_map"]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter=";")
        writer.writeheader()
        for row in surface_rows:
            writer.writerow({k: row.get(k) for k in fields})
    with interval_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["order", "upper", "lower", "active", "relation_source", "positive_fraction", "reference_cells", "floor", "q05", "median_thickness", "q95", "ceiling", "crossings_before", "crossings_after", "floor_violations_before", "floor_violations_after", "extreme_before", "extreme_after", "soft_anomalies_before", "soft_anomalies_after", "coherence_error_before", "coherence_error_after", "hard_anchor_conflicts", "target_source", "target_reference_cells", "target_tolerance", "thickness_before", "thickness_after"]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter=";")
        writer.writeheader()
        for row in interval_rows:
            writer.writerow({k: row.get(k) for k in fields})
    html_path.write_text(_html(report), encoding="utf-8")
    if settings.write_comparison_gallery:
        from .comparison_gallery import build_gallery
        report['comparisons_html']=build_gallery(run_dir,surfaces,before,aligned,report)
        report['elapsed_seconds']=time.time()-started
        html_path.write_text(_html(report),encoding='utf-8')
    report["report_json"] = str(json_path)
    report["report_html"] = str(html_path)
    report["surface_csv"] = str(surface_csv)
    report["interval_csv"] = str(interval_csv)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _emit_progress(total_steps, total_steps, "Этап 2 завершён", progress)
    _emit_log(f"Результаты этапа 2: {run_dir}", log)
    return report


def _parse_order(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--order", default=None)
    parser.add_argument("--reference-reviewed",action="store_true",
                        help="Use a visually reviewed Stage 1 reference; veto new artifacts and retain input detector warnings")
    args = parser.parse_args()
    report = run_alignment(args.stage1_dir, args.output_dir, order_ids=_parse_order(args.order),
                           settings=AlignmentSettings(reference_reviewed=args.reference_reviewed))
    print("REPORT_JSON=" + report["report_json"], flush=True)


if __name__ == "__main__":
    main()
