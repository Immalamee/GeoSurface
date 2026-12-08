from __future__ import annotations

import json
import math
import os
import re
import struct
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt

NODATA_LIMIT = 1.0e29
SURFER_NODATA = np.float32(1.70141e38)


@dataclass(frozen=True)
class GridHeader:
    nx: int
    ny: int
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    @property
    def dx(self) -> float:
        return (self.xmax - self.xmin) / max(self.nx - 1, 1)

    @property
    def dy(self) -> float:
        return (self.ymax - self.ymin) / max(self.ny - 1, 1)

    @property
    def cell_count(self) -> int:
        return self.nx * self.ny

    def x_coords(self) -> np.ndarray:
        return np.linspace(self.xmin, self.xmax, self.nx, dtype=np.float64)

    def y_coords(self) -> np.ndarray:
        return np.linspace(self.ymin, self.ymax, self.ny, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "GridHeader":
        return cls(
            nx=int(row["nx"]), ny=int(row["ny"]),
            xmin=float(row["xmin"]), xmax=float(row["xmax"]),
            ymin=float(row["ymin"]), ymax=float(row["ymax"]),
        )


@dataclass
class GridRecord:
    path: str
    name: str
    role: str
    header: GridHeader
    finite_fraction: float
    finite_cells: int
    missing_cells: int
    order: int = 999
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["header"] = self.header.to_dict()
        return row

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "GridRecord":
        return cls(
            path=str(row["path"]), name=str(row.get("name") or Path(row["path"]).stem),
            role=str(row.get("role", "ignore")), header=GridHeader.from_dict(row["header"]),
            finite_fraction=float(row.get("finite_fraction", 0.0)),
            finite_cells=int(row.get("finite_cells", 0)), missing_cells=int(row.get("missing_cells", 0)),
            order=int(row.get("order", 999)), enabled=bool(row.get("enabled", True)),
        )


def slugify(text: str) -> str:
    value = unicodedata.normalize("NFKD", text)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.lower().replace("ё", "е")
    value = re.sub(r"[^a-zа-я0-9]+", "_", value, flags=re.IGNORECASE).strip("_")
    return value or "grid"


def _clean_values(data: np.ndarray) -> np.ndarray:
    out = np.asarray(data, dtype=np.float32)
    bad = (~np.isfinite(out)) | (np.abs(out) >= NODATA_LIMIT)
    if bad.any():
        out = out.copy()
        out[bad] = np.nan
    return out


def read_grd(path: str | Path) -> tuple[GridHeader, np.ndarray]:
    p = Path(path)
    with p.open("rb") as handle:
        signature = handle.read(4)
    if signature == b"DSAA":
        return _read_dsaa(p)
    if signature == b"DSBB":
        return _read_dsbb(p)
    if signature == b"DSRB":
        raise ValueError(
            f"Файл {p.name} записан в Surfer 7 Binary (DSRB). "
            "Сохраните его как Surfer ASCII Grid (DSAA) или Surfer 6 Binary Grid (DSBB)."
        )
    raise ValueError(f"Неизвестный формат GRD: {p}")


def _read_dsaa(path: Path) -> tuple[GridHeader, np.ndarray]:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        signature = handle.readline().strip().upper()
        if signature != "DSAA":
            raise ValueError(f"Ожидался DSAA: {path}")
        nx, ny = (int(v) for v in handle.readline().split()[:2])
        xmin, xmax = (float(v) for v in handle.readline().split()[:2])
        ymin, ymax = (float(v) for v in handle.readline().split()[:2])
        handle.readline()
        payload = handle.read()
    data = np.fromstring(payload, sep=" ", dtype=np.float32)
    if data.size != nx * ny:
        raise ValueError(f"Повреждённый GRD {path.name}: ожидалось {nx*ny}, прочитано {data.size}")
    return GridHeader(nx, ny, xmin, xmax, ymin, ymax), _clean_values(data.reshape(ny, nx))


def _read_dsbb(path: Path) -> tuple[GridHeader, np.ndarray]:
    with path.open("rb") as handle:
        if handle.read(4) != b"DSBB":
            raise ValueError(f"Ожидался DSBB: {path}")
        nx, ny = struct.unpack("<hh", handle.read(4))
        xmin, xmax, ymin, ymax, _zmin, _zmax = struct.unpack("<6d", handle.read(48))
        data = np.frombuffer(handle.read(), dtype="<f4", count=nx * ny).copy()
    if data.size != nx * ny:
        raise ValueError(f"Повреждённый DSBB {path.name}")
    return GridHeader(nx, ny, xmin, xmax, ymin, ymax), _clean_values(data.reshape(ny, nx))


def write_grd(path: str | Path, header: GridHeader, data: np.ndarray) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(data, dtype=np.float32)
    if arr.shape != header.shape:
        raise ValueError(f"Размер массива {arr.shape} не совпадает с сеткой {header.shape}")
    finite = arr[np.isfinite(arr)]
    zmin = float(np.min(finite)) if finite.size else 0.0
    zmax = float(np.max(finite)) if finite.size else 0.0
    out = np.where(np.isfinite(arr), arr, SURFER_NODATA)
    # A consumer must never see a half-written multi-million-cell GRD. Write
    # beside the destination and publish only after the stream has completed.
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="ascii", newline="\n",
                                         dir=p.parent, prefix=p.name + ".",
                                         suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
            handle.write("DSAA\n")
            handle.write(f"{header.nx} {header.ny}\n")
            handle.write(f"{header.xmin:.12g} {header.xmax:.12g}\n")
            handle.write(f"{header.ymin:.12g} {header.ymax:.12g}\n")
            handle.write(f"{zmin:.12g} {zmax:.12g}\n")
            np.savetxt(handle, out, fmt="%.9g")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, p)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def classify_role(path: Path, finite_fraction: float) -> str:
    text = str(path).lower().replace("\\", "/")
    name = path.stem.lower()
    if any(token in text for token in ("поверхност", "/surface", "/horizon", "horizons")):
        return "surface"
    if any(token in text for token in ("гравик", "gravity", "grav_")):
        return "gravity"
    if any(token in text for token in ("магнит", "magnetic", "mag_")):
        return "magnetic"
    if finite_fraction < 0.92 or any(token in name for token in ("p1", "pg", "k1", "k2", "_j", "_t")):
        return "surface"
    return "auxiliary"


def scan_grids(input_dir: str | Path, progress=None, invalid: list[dict] | None = None) -> list[GridRecord]:
    root = Path(input_dir).expanduser().resolve()
    paths = sorted({*root.rglob("*.grd"), *root.rglob("*.GRD")})
    records: list[GridRecord] = []
    surface_order = 0
    for index, path in enumerate(paths, 1):
        try:
            header, values = read_grd(path)
        except Exception as exc:
            if invalid is not None:
                invalid.append({"name": path.name, "path": str(path), "error": str(exc)})
            if progress:
                progress(index, max(len(paths), 1), f"Пропущен {path.name}: {exc}")
            continue
        finite = np.isfinite(values)
        finite_cells = int(np.count_nonzero(finite))
        fraction = finite_cells / max(values.size, 1)
        role = classify_role(path, fraction)
        order = surface_order if role == "surface" else 999
        if role == "surface":
            surface_order += 1
        records.append(GridRecord(
            path=str(path), name=path.stem, role=role, header=header,
            finite_fraction=float(fraction), finite_cells=finite_cells,
            missing_cells=int(values.size - finite_cells), order=order,
        ))
        if progress:
            progress(index, max(len(paths), 1), f"Прочитан {path.name}")
    return records


def headers_equal(a: GridHeader, b: GridHeader, tol: float = 1.0e-7) -> bool:
    return (
        a.nx == b.nx and a.ny == b.ny and
        abs(a.xmin - b.xmin) <= tol * max(1.0, abs(a.xmin), abs(b.xmin)) and
        abs(a.xmax - b.xmax) <= tol * max(1.0, abs(a.xmax), abs(b.xmax)) and
        abs(a.ymin - b.ymin) <= tol * max(1.0, abs(a.ymin), abs(b.ymin)) and
        abs(a.ymax - b.ymax) <= tol * max(1.0, abs(a.ymax), abs(b.ymax))
    )


def nearest_fill(values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    mask = np.isfinite(arr) if valid is None else np.asarray(valid, dtype=bool)
    if not mask.any():
        return np.zeros_like(arr, dtype=np.float32)
    if mask.all():
        return arr.copy()
    indices = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    out = arr.copy()
    out[~mask] = arr[tuple(axis[~mask] for axis in indices)]
    return out.astype(np.float32)


def resample_grid(source_header: GridHeader, values: np.ndarray, target_header: GridHeader) -> np.ndarray:
    if headers_equal(source_header, target_header):
        return np.asarray(values, dtype=np.float32).copy()
    sy = source_header.y_coords()
    sx = source_header.x_coords()
    finite = np.isfinite(values)
    if not finite.any():
        return np.full(target_header.shape, np.nan, dtype=np.float32)
    filled = nearest_fill(values, finite)
    value_interp = RegularGridInterpolator((sy, sx), filled, bounds_error=False, fill_value=np.nan)
    mask_interp = RegularGridInterpolator((sy, sx), finite.astype(np.float32), method="nearest", bounds_error=False, fill_value=0.0)
    ty = target_header.y_coords()
    tx = target_header.x_coords()
    yy, xx = np.meshgrid(ty, tx, indexing="ij")
    points = np.column_stack((yy.ravel(), xx.ravel()))
    out = value_interp(points).reshape(target_header.shape).astype(np.float32)
    support = mask_interp(points).reshape(target_header.shape) > 0.5
    inside = (
        (xx >= source_header.xmin) & (xx <= source_header.xmax) &
        (yy >= source_header.ymin) & (yy <= source_header.ymax)
    )
    out[~(support & inside)] = np.nan
    return out


def choose_target_header(records: Iterable[GridRecord], target: dict[str, Any] | None = None) -> GridHeader:
    rows = [r for r in records if r.enabled and r.role != "ignore"]
    if not rows:
        raise ValueError("Не выбрано ни одной сетки")
    target = target or {"mode": "auto"}
    mode = str(target.get("mode", "auto"))
    if mode == "manual":
        return GridHeader.from_dict(target)
    if mode == "reference":
        ref = str(target.get("reference", ""))
        for row in rows:
            if row.path == ref or row.name == ref:
                return row.header
        raise ValueError("Опорная сетка для результата не найдена")


    groups: dict[tuple[Any, ...], list[GridRecord]] = {}
    for row in rows:
        h = row.header
        key = (h.nx, h.ny, round(h.xmin, 6), round(h.xmax, 6), round(h.ymin, 6), round(h.ymax, 6))
        groups.setdefault(key, []).append(row)
    ranked = sorted(
        groups.values(),
        key=lambda group: (
            sum(2 if r.role in {"gravity", "magnetic", "auxiliary"} else 1 for r in group),
            group[0].header.cell_count,
        ),
        reverse=True,
    )
    return ranked[0][0].header


def save_project(path: str | Path, project: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")


def load_project(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
