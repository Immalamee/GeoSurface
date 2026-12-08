"""Spatial checks and correction-field regularization for Stage 2.

All tests compare the aligned map against the Stage 1 map on the same XY grid.
Known cells are excluded from the statistics and never altered by this module.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, uniform_filter


def _grad(z: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(z.astype(np.float64))
    return np.hypot(gx, gy)


def _directional_energy(before: np.ndarray, after: np.ndarray, mutable: np.ndarray, scale: float) -> tuple[float, float, float, np.ndarray, int]:
    """Compare the strongest oriented high-frequency FFT band in overlapping tiles."""
    ny, nx = before.shape
    side = min(64, ny, nx)
    if side < 24:
        return 1.0, 0.0, 0.0, np.zeros_like(mutable), 0
    step = max(12, side // 2)
    ys = list(range(0, ny - side + 1, step))
    xs = list(range(0, nx - side + 1, step))
    if ys[-1] != ny - side:
        ys.append(ny - side)
    if xs[-1] != nx - side:
        xs.append(nx - side)
    fy = np.fft.fftfreq(side)[:, None]
    fx = np.fft.rfftfreq(side)[None, :]
    radius = np.hypot(fx, fy)
    angle = np.mod(np.arctan2(fy, fx), np.pi)
    band = (radius >= 3.0 / side) & (radius <= 0.22)
    sectors = [band & (angle >= k * np.pi / 12) & (angle < (k + 1) * np.pi / 12) for k in range(12)]
    window = np.outer(np.hanning(side), np.hanning(side))
    coord=np.arange(side,dtype=np.float64)-(side-1)/2
    cx=coord[None,:];cy=coord[:,None];variance=float(np.mean(coord**2))
    def detrend(tile):
        # A regional tilt is not a stripe. Mean removal alone leaks a plane
        # through the window into directional FFT bands.
        return tile-np.mean(tile)-np.mean(tile*cx)/variance*cx-np.mean(tile*cy)/variance*cy
    ratios: list[float] = []
    excesses: list[float] = []
    scores: list[float] = []
    directional_mask = np.zeros_like(mutable, dtype=bool)
    directional_tiles = 0
    amplitude_floor = max(0.0015 * scale, 1.0e-6)
    for y in ys:
        for x in xs:
            region = mutable[y:y + side, x:x + side]
            if np.mean(region) < 0.6:
                continue
            b = before[y:y + side, x:x + side].astype(np.float64)
            a = after[y:y + side, x:x + side].astype(np.float64)
            b=detrend(b);a=detrend(a)
            eb = np.abs(np.fft.rfft2(b * window)) ** 2
            ea = np.abs(np.fft.rfft2(a * window)) ** 2
            d = a-b
            ed = np.abs(np.fft.rfft2((d - np.mean(d)) * window)) ** 2
            directional_density = np.array([float(np.sum(ed[s])) / max(int(np.count_nonzero(s)), 1) for s in sectors])
            base = np.array([float(np.sum(eb[s])) for s in sectors])
            aligned = np.array([float(np.sum(ea[s])) for s in sectors])
            norm = max(float(np.sum(window ** 2)) * side * side, 1.0)
            floor = amplitude_floor ** 2 * norm
            concentration = float(np.max(directional_density) / max(float(np.median(directional_density)), floor / 20.0))
            if concentration < 40.0 or float(np.sum(ed[band])) <= floor:
                continue
            directional_tiles += 1
            directional_mask[y:y + side, x:x + side] |= region
            strongest = int(np.argmax(aligned - base))
            before_power = base[strongest]
            after_power = aligned[strongest]
            ratios.append(float(np.sqrt((after_power + floor) / (before_power + floor))))
            excesses.append(float(np.sqrt(max(after_power - before_power, 0.0) / norm) / max(scale, 1.0e-6)))
            scores.append(float(np.sqrt(max(after_power, 0.0) / norm) / max(scale, 1.0e-6)))
    if not ratios:
        return 1.0, 0.0, 0.0, directional_mask, 0
    return float(np.percentile(ratios, 95)), float(np.percentile(excesses, 95)), float(np.percentile(scores, 95)), directional_mask, directional_tiles


def measure_spatial_artifacts(before: np.ndarray, after: np.ndarray, mutable: np.ndarray, scale: float) -> dict[str, float | int]:
    before = np.asarray(before, dtype=np.float32)
    after = np.asarray(after, dtype=np.float32)
    mutable = np.asarray(mutable, dtype=bool) & np.isfinite(before) & np.isfinite(after)
    if before.shape != after.shape or before.shape != mutable.shape:
        raise ValueError("Spatial guard: shapes do not match")
    if not np.any(mutable):
        return dict(stripe_ratio=1.0, new_directional_energy=0.0, stripe_score_after=0.0,
                    gradient_artifact_area=0.0, correction_roughness=0.0)
    delta = (after - before).astype(np.float64)
    # Removing a broad trend isolates line texture and avoids flagging regional tilt.
    b_detail = before - gaussian_filter(before, 5.0, mode="nearest")
    a_detail = after - gaussian_filter(after, 5.0, mode="nearest")
    gb = _grad(b_detail)
    ga = _grad(a_detail)
    gd = _grad(delta)
    local_base = uniform_filter(gb, size=9, mode="nearest")
    floor = max(float(np.percentile(gb[mutable], 75)) * 0.35, scale * 0.0015, 1.0e-6)
    novel = (ga > np.maximum(1.25 * local_base, floor)) & (gd > np.maximum(0.55 * local_base, floor))
    ratio, energy, score, directional_mask, directional_tiles = _directional_energy(before, after, mutable, scale)
    area = float(np.mean((novel & directional_mask)[mutable]))
    roughness = float(np.percentile(gd[mutable], 90) / max(float(np.percentile(gb[mutable], 90)), scale * 0.002, 1.0e-6))
    return dict(stripe_ratio=ratio, new_directional_energy=energy, stripe_score_after=score,
                gradient_artifact_area=area, correction_roughness=roughness,
                directional_tiles=directional_tiles)


def smooth_correction(before: np.ndarray, after: np.ndarray, known: np.ndarray,
                      barrier: np.ndarray, sigma: float, strength: float,
                      min_edge_weight: float = 0.30) -> np.ndarray:
    """Smooth only ΔZ, using structural edges and known cells as hard barriers."""
    mutable = ~known
    delta = (after - before).astype(np.float32)
    support = mutable.astype(np.float32)
    numerator = gaussian_filter(np.where(mutable, delta, 0.0), sigma, mode="nearest")
    denominator = gaussian_filter(support, sigma, mode="nearest")
    smooth = numerator / np.maximum(denominator, 1.0e-5)
    distance = distance_transform_edt(mutable).astype(np.float32)
    fade = np.clip(distance / 4.0, 0.0, 1.0)
    # Stage 1 can contain faint rays already. A strong barrier along those rays
    # would otherwise prevent smoothing precisely where Stage 2 amplifies them.
    weight = strength * fade * np.clip(1.0 - barrier, min_edge_weight, 1.0)
    result = before + ((1.0 - weight) * delta + weight * smooth)
    result = np.asarray(result, dtype=np.float32)
    result[known] = before[known]
    return result
