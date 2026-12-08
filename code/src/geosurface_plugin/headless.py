from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .grid_data import GridRecord, save_project, scan_grids
from .local_agent import DEFAULT_MODEL
from .reconstruction_engine import SCHEMA, Settings, run_project


def _resolve(base: Path, value: str | None) -> Path:
    if not value:
        raise ValueError("В конфигурации не указан обязательный путь")
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = (base / p).resolve()
    else:
        p = p.resolve()
    return p


def _target_record(transforms: list[GridRecord], reference: str | None = None) -> GridRecord:
    if not transforms:
        raise ValueError("Не найдено ни одного трансформанта")
    if reference:
        ref = reference.lower()
        for row in transforms:
            if row.path.lower() == ref or row.name.lower() == ref or Path(row.path).name.lower() == ref:
                return row
        raise ValueError(f"Опорный трансформант не найден: {reference}")
    groups: dict[tuple[Any, ...], list[GridRecord]] = {}
    for row in transforms:
        h = row.header
        key = (h.nx, h.ny, round(h.xmin, 5), round(h.xmax, 5), round(h.ymin, 5), round(h.ymax, 5))
        groups.setdefault(key, []).append(row)
    ranked = sorted(
        groups.values(),
        key=lambda g: (len(g), -abs(g[0].header.dx * g[0].header.dy), g[0].header.cell_count),
        reverse=True,
    )
    return ranked[0][0]


def build_project_from_config(config_path: str | Path) -> Path:
    config_file = Path(config_path).expanduser().resolve()
    cfg = json.loads(config_file.read_text(encoding="utf-8-sig"))
    base = config_file.parent

    surface_dir = _resolve(base, cfg.get("surface_dir"))
    transform_dir = _resolve(base, cfg.get("transform_dir"))
    output_dir = _resolve(base, cfg.get("output_dir", "./results"))
    if not surface_dir.is_dir():
        raise ValueError(f"Папка поверхностей не найдена: {surface_dir}")
    if not transform_dir.is_dir():
        raise ValueError(f"Папка трансформантов не найдена: {transform_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    invalid = []
    surfaces = scan_grids(surface_dir, invalid=invalid)
    transforms = scan_grids(transform_dir, invalid=invalid)
    if not surfaces:
        raise ValueError("В папке поверхностей не найдено читаемых GRD")
    if not transforms:
        raise ValueError("В папке трансформантов не найдено читаемых GRD")
    for i, row in enumerate(surfaces):
        row.role = "surface"
        row.order = i
    for row in transforms:
        row.role = "auxiliary"
        row.order = 999

    target = _target_record(transforms, cfg.get("reference_transform"))
    settings_dict = dict(cfg.get("settings") or {})
    # Friendly aliases used in the example config.
    if "use_qwen" in cfg and "use_ollama" not in settings_dict:
        settings_dict["use_ollama"] = bool(cfg["use_qwen"])
    if "qwen_model" in cfg and "ollama_model" not in settings_dict:
        settings_dict["ollama_model"] = str(cfg["qwen_model"] or DEFAULT_MODEL)
    if "use_gpu" in cfg and "use_gpu_automatically" not in settings_dict:
        settings_dict["use_gpu_automatically"] = bool(cfg["use_gpu"])
    settings = Settings.from_dict(settings_dict)

    records = surfaces + transforms
    project = {
        "schema": SCHEMA,
        "input_dir": str(surface_dir.parent),
        "surface_dir": str(surface_dir),
        "transform_dir": str(transform_dir),
        "output_dir": str(output_dir),
        "files": [row.to_dict() for row in records],
        "scan_invalid_inputs": invalid,
        "target": {"mode": "reference", "reference": target.path},
        "settings": asdict(settings),
        "headless_config": str(config_file),
    }
    project_path = output_dir / "surface_completion_project.json"
    save_project(project_path, project)
    return project_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GeoSurface: запуск этапа 1 без графического диалога")
    parser.add_argument("--config", required=True, help="JSON-файл с surface_dir, transform_dir, output_dir и settings")
    parser.add_argument("--build-only", action="store_true", help="Только сформировать project.json, не запускать расчёт")
    args = parser.parse_args(argv)
    try:
        project = build_project_from_config(args.config)
        print(f"PROJECT_JSON={project}", flush=True)
        if args.build_only:
            return 0
        report = run_project(project)
        print(f"QUALITY_REPORT={Path(report['output_dir']) / 'quality_report.json'}", flush=True)
        print(f"REPORT_HTML={report['report_html']}", flush=True)
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
