"""Diagnostic for boundary-centred fan texture in forecast thickness maps.

This is a veto, never an automatic smoother: strong geology near an input
boundary must be inspected rather than erased by a generic filter.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter,uniform_filter1d


def boundary_ray_score(gap: np.ndarray, known: np.ndarray, cell_size: float | tuple[float,float]) -> dict:
    stride = max(1, int(np.ceil(max(gap.shape) / 1200)))
    z = np.asarray(gap[::stride, ::stride], dtype=np.float32)
    k = np.asarray(known[::stride, ::stride], dtype=bool)
    if k.all() and np.isfinite(z).all():
        return {'evaluated':True,'not_applicable':True,'reason':'no forecast cells',
                'ray_fraction':0.,'localized_fan_detected':False,'worst_local_ray_fraction':0.}
    if not k.any() or not np.isfinite(z).all():
        return {"evaluated": False, "reason": "insufficient known/forecast or nonfinite thickness"}
    dx,dy=cell_size if isinstance(cell_size,(tuple,list)) else (cell_size,cell_size)
    rx,ry=max(abs(float(dx))*stride,1e-9),max(abs(float(dy))*stride,1e-9)
    resolution=min(rx,ry)
    distance, indices = distance_transform_edt(~k,sampling=(ry,rx), return_indices=True)
    y, x = np.indices(z.shape, dtype=np.float32)
    uy = (y - indices[0])*ry / np.maximum(distance, resolution)
    ux = (x - indices[1])*rx / np.maximum(distance, resolution)
    evaluation = (~k) & (distance > 4000.0) & (distance < 50000.0)
    count = int(np.count_nonzero(evaluation))
    distance_band='regional_4_to_50_km'
    if count < 100:
        # Small projects still need an artifact check. Use the available
        # footprint, keeping the original regional band for regional inputs.
        evaluation=(~k)&(distance>max(resolution,float(distance.max())*.1))
        count=int(evaluation.sum());distance_band='adaptive_small_footprint'
        if count<100:
            return {'evaluated':True,'not_applicable':True,
                'reason':'footprint too small for a fan-pattern statistic',
                'ray_fraction':0.,'localized_fan_detected':False,'worst_local_ray_fraction':0.,
                'requires_input_warning':True,'evaluated_cells':count}
    # A regional affine ramp produces Gaussian edge residuals without any
    # stripes. Remove that ramp before measuring oscillatory texture.
    sample=max(1,int(np.ceil(np.sqrt(z.size/30000))))
    xx=x/max(z.shape[1]-1,1);yy=y/max(z.shape[0]-1,1)
    design=np.column_stack([np.ones(xx[::sample,::sample].size),xx[::sample,::sample].ravel(),yy[::sample,::sample].ravel()])
    coef=np.linalg.lstsq(design,z[::sample,::sample].ravel(),rcond=None)[0]
    detrended=z-(coef[0]+coef[1]*xx+coef[2]*yy)
    highpass = detrended - gaussian_filter(detrended, sigma=(float(np.clip(4800/ry,4,32)),float(np.clip(4800/rx,4,32))))
    gy, gx = np.gradient(highpass,ry,rx)
    sigma = (float(np.clip(2000/ry,2,16)),float(np.clip(2000/rx,2,16)))
    jxx = gaussian_filter(gx * gx, sigma)
    jyy = gaussian_filter(gy * gy, sigma)
    jxy = gaussian_filter(gx * gy, sigma)
    numerical_energy=max((np.finfo(np.float32).eps*max(float(np.max(np.abs(z))),1e-12)/resolution)**2*16,1e-24)
    trace = np.maximum(jxx + jyy, numerical_energy)
    coherence = np.sqrt((jxx - jyy)**2 + 4 * jxy**2) / trace
    alignment = 1 - (jxx * ux**2 + 2 * jxy * ux * uy + jyy * uy**2) / trace
    # Orientation alone falsely labels weak, smooth regional bands as rays.
    # Require substantial high-frequency energy above the measured texture.
    baseline = float(np.median(trace[k]))
    min_energy = max(4 * baseline, .01 * float(np.var(highpass[evaluation]))/resolution**2, numerical_energy)
    # A single repaired bump is not a fan. Require repeated sign changes,
    # together with directional coherence and radial orientation.
    deadband=max(float(np.std(highpass[evaluation]))*.03,np.sqrt(numerical_energy)*resolution)
    signs=np.sign(np.where(np.abs(highpass)>deadband,highpass,0.))
    cx=np.zeros_like(z);cy=np.zeros_like(z)
    cx[:,1:]=(signs[:,1:]*signs[:,:-1]<0);cy[1:]=(signs[1:]*signs[:-1]<0)
    sx=min(65,max(z.shape[1]-1,1));sy=min(65,max(z.shape[0]-1,1))
    oscillatory=np.maximum(uniform_filter1d(cx,sx,axis=1)*sx,uniform_filter1d(cy,sy,axis=0)*sy)>=3
    suspect = evaluation & oscillatory & (trace > min_energy) & (coherence > .5) & (alignment > .75)
    # A fan occupies a small sector of the forecast. Dividing its cells by
    # the entire forecast footprint diluted real failures to ~1–2% on the
    # September 2026 seven-horizon run. Keep the global score for context,
    # but gate on sufficiently populated local tiles as well.
    tile_y=max(32,int(round(25600/ry)));tile_x=max(32,int(round(25600/rx)))
    tile_size=max(tile_y,tile_x)
    local_rows = []
    for row in range(0, z.shape[0], tile_y):
        for col in range(0, z.shape[1], tile_x):
            region = np.s_[row:row + tile_y, col:col + tile_x]
            evaluated = int(np.count_nonzero(evaluation[region]))
            if evaluated < max(750, tile_y * tile_x // 20):
                continue
            local_rows.append({"row": row, "col": col,
                               "evaluated_cells": evaluated,
                               "ray_fraction": float(np.count_nonzero(suspect[region]) / evaluated)})
    local_rows.sort(key=lambda item: item["ray_fraction"], reverse=True)
    strong = [item for item in local_rows if item["ray_fraction"] > .08]
    localized_fan = bool(local_rows and local_rows[0]["ray_fraction"] > .20) or any(
        a["row"] != b["row"] and a["col"] != b["col"]
        for i, a in enumerate(strong) for b in strong[i + 1:]
    )
    return {"evaluated": True, "distance_band":distance_band,"ray_fraction": float(np.count_nonzero(suspect) / count),
            "evaluated_cells": count, "suspect_cells": int(np.count_nonzero(suspect)),
            "sample_stride": stride, "energy_threshold": min_energy,
            "worst_local_ray_fraction": local_rows[0]["ray_fraction"] if local_rows else 0.0,
            "local_tile_size": tile_size, "worst_local_tiles": local_rows[:5],
            "localized_fan_detected": localized_fan}


def assess_stage1_rays(outputs: list[np.ndarray], known_masks: list[np.ndarray],
                       relations: list[dict], cell_size: float,
                       max_fraction: float = .20) -> dict:
    rows = []
    for relation in relations:
        if not relation.get("active"):
            continue
        ui, li = relation["upper_index"], relation["lower_index"]
        # The common known footprint is the only location with measured thickness.
        known = known_masks[ui] & known_masks[li]
        row = boundary_ray_score(outputs[li] - outputs[ui], known, cell_size)
        rows.append({"upper": relation["upper"], "lower": relation["lower"], **row,
                     "blocked": bool(row.get("evaluated") and
                                     (row["ray_fraction"] > max_fraction or
                                      row["localized_fan_detected"]))})
    return {"enabled": True, "threshold": max_fraction,
            "local_pattern": "two_distinct_rows_and_columns_above_8_percent_or_one_above_20_percent",
            "passed": bool(rows) and all(r.get("evaluated") and not r["blocked"] for r in rows),
            "intervals": rows}
