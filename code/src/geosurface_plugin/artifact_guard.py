from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d


@dataclass
class ArtifactGuardSettings:
    seam_enabled: bool = True
    stripe_enabled: bool = True
    seam_width: int = 0
    seam_ratio_trigger: float = 1.35
    seam_max_fraction_of_scale: float = 0.25
    stripe_sigma: float = 6.0
    stripe_ratio_trigger: float = 1.35
    stripe_max_fraction_of_scale: float = 0.07
    stripe_min_fraction_of_scale: float = 0.0015


def _safe_median(values: np.ndarray, default: float = 0.0) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if values.size else float(default)


def _robust_amp(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    med = float(np.median(values))
    return float(np.percentile(np.abs(values - med), 95.0))


def _boundary_gradient_score(values: np.ndarray, known: np.ndarray) -> dict[str, float]:
    z = np.asarray(values, dtype=np.float64)
    known = np.asarray(known, dtype=bool)
    cross: list[np.ndarray] = []
    interior: list[np.ndarray] = []

    pair_masks = [
        (known[:, :-1], known[:, 1:], z[:, :-1], z[:, 1:]),
        (known[:-1, :], known[1:, :], z[:-1, :], z[1:, :]),
    ]
    for a_known, b_known, a, b in pair_masks:
        finite = np.isfinite(a) & np.isfinite(b)
        c = finite & (a_known != b_known)
        if np.any(c):
            cross.append(np.abs(a[c] - b[c]))
        i = finite & (a_known == b_known)
        if np.any(i):
            interior.append(np.abs(a[i] - b[i]))
    cross_vals = np.concatenate(cross) if cross else np.empty(0, dtype=np.float64)
    int_vals = np.concatenate(interior) if interior else np.empty(0, dtype=np.float64)
    cross_med = _safe_median(cross_vals)
    int_med = _safe_median(int_vals)
    int_p80 = float(np.percentile(int_vals, 80.0)) if int_vals.size else max(int_med, 1.0e-9)
    denom = max(int_p80, int_med, 1.0e-9)
    return {
        "cross_median": cross_med,
        "interior_p80": int_p80,
        "ratio": float(cross_med / denom),
        "samples": int(cross_vals.size),
    }


def _auto_seam_width(shape: tuple[int, int], requested: int) -> int:
    if requested and requested > 0:
        return int(requested)
    return int(np.clip(round(0.012 * min(shape)), 10, 32))


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _apply_seam_blend(
    source_values: np.ndarray,
    known: np.ndarray,
    prediction: np.ndarray,
    smooth_reference: np.ndarray,
    robust_scale: float,
    settings: ArtifactGuardSettings,
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    out = np.asarray(prediction, dtype=np.float32).copy()
    before = _boundary_gradient_score(out, known)
    width = _auto_seam_width(out.shape, settings.seam_width)
    if not settings.seam_enabled or before["samples"] < 20 or before["ratio"] < settings.seam_ratio_trigger:
        return out, {"applied": False, "width": width, "before": before, "after": before}

    distance = distance_transform_edt(~known).astype(np.float32)
    band = (~known) & (distance <= float(width))
    if not np.any(band):
        return out, {"applied": False, "width": width, "before": before, "after": before}

    ref = np.asarray(smooth_reference, dtype=np.float32)
    if ref.shape != out.shape:
        raise ValueError("smooth_reference shape mismatch")
    t = _smoothstep(distance / max(float(width), 1.0)).astype(np.float32)
    # Near the source boundary favour the globally smooth continuation; farther away restore the selected champion.
    candidate = out.copy()
    candidate[band] = (t[band] * out[band] + (1.0 - t[band]) * ref[band]).astype(np.float32)

    # Hard limit: seam repair must not be able to rewrite the extrapolated field wholesale.
    max_delta = max(float(robust_scale) * settings.seam_max_fraction_of_scale, 1.0e-6)
    delta = np.clip(candidate - out, -max_delta, max_delta).astype(np.float32)
    candidate = out + delta
    candidate[known] = np.asarray(source_values, dtype=np.float32)[known]
    after = _boundary_gradient_score(candidate, known)

    # Only accept structural improvement; otherwise retain the original champion.
    accepted = after["ratio"] < before["ratio"] * 0.94 or after["cross_median"] < before["cross_median"] * 0.90
    if not accepted:
        return out, {"applied": False, "width": width, "before": before, "after": after, "rejected": True}
    return candidate.astype(np.float32), {
        "applied": True,
        "width": width,
        "before": before,
        "after": after,
        "changed_cells": int(np.count_nonzero(np.abs(delta) > 1.0e-7)),
        "delta_p95": float(np.percentile(np.abs(delta[band]), 95.0)) if np.any(band) else 0.0,
        "delta_max": float(np.max(np.abs(delta[band]))) if np.any(band) else 0.0,
    }


def _axis_profile(residual: np.ndarray, mask: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    n = residual.shape[axis]
    profile = np.full(n, np.nan, dtype=np.float64)
    support = np.zeros(n, dtype=np.float64)
    if axis == 0:
        for i in range(n):
            use = mask[i, :] & np.isfinite(residual[i, :])
            support[i] = np.mean(use) if use.size else 0.0
            if np.count_nonzero(use) >= max(16, int(0.05 * residual.shape[1])):
                profile[i] = np.median(residual[i, use])
    else:
        for i in range(n):
            use = mask[:, i] & np.isfinite(residual[:, i])
            support[i] = np.mean(use) if use.size else 0.0
            if np.count_nonzero(use) >= max(16, int(0.05 * residual.shape[0])):
                profile[i] = np.median(residual[use, i])
    finite = np.isfinite(profile)
    if np.any(finite):
        x = np.arange(n)
        profile[~finite] = np.interp(x[~finite], x[finite], profile[finite])
    else:
        profile[:] = 0.0
    return profile, support


def _stripe_components(prediction: np.ndarray, known: np.ndarray, sigma: float) -> dict[str, np.ndarray | float]:
    z = np.asarray(prediction, dtype=np.float32)
    known = np.asarray(known, dtype=bool)
    unknown = ~known
    # A 2-D low-pass removes broad geology from the directional test. Only
    # line-wise high-frequency bias should remain. We estimate the same
    # directional statistic on known cells as a reference, so genuine
    # geological lineation present in the source is not removed.
    low = gaussian_filter(z, sigma=max(2.0, sigma * 0.55), mode="nearest").astype(np.float32)
    residual = (z - low).astype(np.float32)
    row_profile, row_support = _axis_profile(residual, unknown, axis=0)
    col_profile, col_support = _axis_profile(residual, unknown, axis=1)
    ref_row_profile, ref_row_support = _axis_profile(residual, known, axis=0)
    ref_col_profile, ref_col_support = _axis_profile(residual, known, axis=1)
    row_low = gaussian_filter1d(row_profile, sigma=max(2.0, sigma), mode="nearest")
    col_low = gaussian_filter1d(col_profile, sigma=max(2.0, sigma), mode="nearest")
    ref_row_low = gaussian_filter1d(ref_row_profile, sigma=max(2.0, sigma), mode="nearest")
    ref_col_low = gaussian_filter1d(ref_col_profile, sigma=max(2.0, sigma), mode="nearest")
    row_component = row_profile - row_low
    col_component = col_profile - col_low
    ref_row_component = ref_row_profile - ref_row_low
    ref_col_component = ref_col_profile - ref_col_low
    row_amp = _robust_amp(row_component[row_support > 0.10])
    col_amp = _robust_amp(col_component[col_support > 0.10])
    ref_row_amp = _robust_amp(ref_row_component[ref_row_support > 0.10])
    ref_col_amp = _robust_amp(ref_col_component[ref_col_support > 0.10])
    return {
        "row": row_component.astype(np.float32),
        "col": col_component.astype(np.float32),
        "row_amp": float(row_amp),
        "col_amp": float(col_amp),
        "ref_row_amp": float(ref_row_amp),
        "ref_col_amp": float(ref_col_amp),
    }


def _apply_destripe(
    source_values: np.ndarray,
    known: np.ndarray,
    prediction: np.ndarray,
    robust_scale: float,
    settings: ArtifactGuardSettings,
) -> tuple[np.ndarray, dict[str, float | bool | str | int]]:
    out = np.asarray(prediction, dtype=np.float32).copy()
    if not settings.stripe_enabled or not np.any(~known):
        return out, {"applied": False, "orientation": "none"}
    comp = _stripe_components(out, known, settings.stripe_sigma)
    row_amp = float(comp["row_amp"])
    col_amp = float(comp["col_amp"])
    min_amp = max(float(robust_scale) * settings.stripe_min_fraction_of_scale, 1.0e-6)

    ref_row_amp = float(comp.get("ref_row_amp", 0.0))
    ref_col_amp = float(comp.get("ref_col_amp", 0.0))
    row_excess = row_amp / max(ref_row_amp, min_amp, 1.0e-9)
    col_excess = col_amp / max(ref_col_amp, min_amp, 1.0e-9)

    orientation = "none"
    if (
        row_amp >= min_amp
        and row_excess >= 2.0
        and row_amp >= settings.stripe_ratio_trigger * max(col_amp, 1.0e-9)
    ):
        orientation = "horizontal"
    elif (
        col_amp >= min_amp
        and col_excess >= 2.0
        and col_amp >= settings.stripe_ratio_trigger * max(row_amp, 1.0e-9)
    ):
        orientation = "vertical"
    elif row_excess >= 2.2 and col_excess >= 2.2 and max(row_amp, col_amp) >= 2.0 * min_amp:
        orientation = "both"
    if orientation == "none":
        return out, {
            "applied": False, "orientation": orientation,
            "row_amp_before": row_amp, "col_amp_before": col_amp,
            "reference_row_amp": ref_row_amp, "reference_col_amp": ref_col_amp,
            "row_excess_ratio": row_excess, "col_excess_ratio": col_excess,
        }

    distance = distance_transform_edt(~known).astype(np.float32)
    taper = _smoothstep((distance - 2.0) / 12.0).astype(np.float32)
    taper[known] = 0.0
    max_delta = max(float(robust_scale) * settings.stripe_max_fraction_of_scale, 1.0e-6)
    correction = np.zeros_like(out, dtype=np.float32)
    if orientation in {"horizontal", "both"}:
        correction += np.asarray(comp["row"], dtype=np.float32)[:, None]
    if orientation in {"vertical", "both"}:
        correction += np.asarray(comp["col"], dtype=np.float32)[None, :]
    if orientation == "both":
        correction *= np.float32(0.65)
    correction = np.clip(correction, -max_delta, max_delta) * taper
    candidate = (out - correction).astype(np.float32)
    candidate[known] = np.asarray(source_values, dtype=np.float32)[known]
    after_comp = _stripe_components(candidate, known, settings.stripe_sigma)
    after_row = float(after_comp["row_amp"])
    after_col = float(after_comp["col_amp"])
    before_score = max(row_amp, col_amp)
    after_score = max(after_row, after_col)
    accepted = after_score <= before_score * 0.84
    if not accepted:
        return out, {
            "applied": False, "orientation": orientation, "rejected": True,
            "row_amp_before": row_amp, "col_amp_before": col_amp,
            "reference_row_amp": ref_row_amp, "reference_col_amp": ref_col_amp,
            "row_excess_ratio": row_excess, "col_excess_ratio": col_excess,
            "row_amp_after": after_row, "col_amp_after": after_col,
        }
    changed = (~known) & (np.abs(correction) > 1.0e-7)
    return candidate, {
        "applied": True, "orientation": orientation,
        "row_amp_before": row_amp, "col_amp_before": col_amp,
        "reference_row_amp": ref_row_amp, "reference_col_amp": ref_col_amp,
        "row_excess_ratio": row_excess, "col_excess_ratio": col_excess,
        "row_amp_after": after_row, "col_amp_after": after_col,
        "changed_cells": int(np.count_nonzero(changed)),
        "delta_p95": float(np.percentile(np.abs(correction[changed]), 95.0)) if np.any(changed) else 0.0,
        "delta_max": float(np.max(np.abs(correction[changed]))) if np.any(changed) else 0.0,
    }


def repair_extrapolation_artifacts(
    source_values: np.ndarray,
    known: np.ndarray,
    prediction: np.ndarray,
    smooth_reference: np.ndarray,
    robust_scale: float,
    settings: ArtifactGuardSettings | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    cfg = settings or ArtifactGuardSettings()
    initial = np.asarray(prediction, dtype=np.float32).copy()
    initial[known] = np.asarray(source_values, dtype=np.float32)[known]
    seam_fixed, seam_diag = _apply_seam_blend(source_values, known, initial, smooth_reference, robust_scale, cfg)
    stripe_fixed, stripe_diag = _apply_destripe(source_values, known, seam_fixed, robust_scale, cfg)
    stripe_fixed[known] = np.asarray(source_values, dtype=np.float32)[known]
    delta = np.abs(stripe_fixed - initial)
    unknown = ~known
    diag: dict[str, object] = {
        "applied": bool(seam_diag.get("applied") or stripe_diag.get("applied")),
        "method": "feathered_boundary_plus_directional_robust_destriping",
        "seam": seam_diag,
        "stripe": stripe_diag,
        "settings": asdict(cfg),
        "known_cells_preserved": bool(np.array_equal(stripe_fixed[known], np.asarray(source_values, dtype=np.float32)[known])),
        "total_delta_p95": float(np.percentile(delta[unknown], 95.0)) if np.any(unknown) else 0.0,
        "total_delta_max": float(np.max(delta[unknown])) if np.any(unknown) else 0.0,
    }
    return stripe_fixed.astype(np.float32), diag
