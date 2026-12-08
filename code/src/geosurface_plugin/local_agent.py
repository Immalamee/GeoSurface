from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b")
ALLOWED_HEAVY = {"rbf", "feature_boost", "neural_residual", "extra_anisotropy"}


@dataclass
class SearchPlan:
    model: str
    source: str
    surface_plans: dict[str, dict[str, Any]]
    notes: list[str]


def _request(url: str, payload: dict[str, Any] | None = None, timeout: float = 8.0) -> Any:
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="GET" if payload is None else "POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def discover_models(base_url: str = DEFAULT_URL, timeout: float = 3.0) -> list[str]:
    try:
        payload = _request(f"{base_url}/api/tags", timeout=timeout)
    except Exception:
        return []
    return [str(row.get("name", "")).strip() for row in payload.get("models", []) if row.get("name")]


def select_model(models: list[str], preferred: str = DEFAULT_MODEL) -> str:
    if preferred in models:
        return preferred
    root = preferred.split(":", 1)[0].lower()
    for model in models:
        if model.lower().split(":", 1)[0] == root:
            return model
    qwen = [m for m in models if "qwen" in m.lower()]
    if qwen:
        def rank(name: str) -> tuple[int, int, str]:
            low = name.lower()
            score = 100 if "3.5" in low else 0
            sizes = [int(v) for v in re.findall(r"(\d{1,3})b", low)]
            return score, max(sizes, default=0), name
        return sorted(qwen, key=rank, reverse=True)[0]
    return models[0] if models else preferred


def fallback_plan(diagnostics: list[dict[str, Any]], model: str = DEFAULT_MODEL) -> SearchPlan:
    plans: dict[str, dict[str, Any]] = {}
    for row in diagnostics:
        sid = str(row["surface_id"])
        p80 = float(row.get("quick_normalized_p80", 1.0))
        r2 = float(row.get("quick_r2", -1.0))
        feature_signal = float(row.get("feature_signal", 0.0))
        families = ["feature_boost"]
        if p80 > 0.20 or r2 < 0.25:
            families.append("extra_anisotropy")
        if p80 > 0.32 or r2 < 0.05:
            families.append("rbf")
        if bool(row.get("gpu_available")) and (p80 > 0.18 or r2 < 0.30):
            families.append("neural_residual")
        plans[sid] = {
            "heavy_families": list(dict.fromkeys(families)),
            "polynomial_degrees": [2, 3],
            "anisotropy_ratios": [0.58, 0.78],
            "reason": "Детерминированный расширенный поиск по результатам пространственной валидации.",
        }
    return SearchPlan(
        model=model, source="deterministic", surface_plans=plans,
        notes=["Ollama недоступен или его план не прошёл строгую проверку. Числовой поиск продолжен без языковой модели."],
    )


def request_plan(
    diagnostics: list[dict[str, Any]], model: str | None = None,
    base_url: str = DEFAULT_URL, timeout: float = 90.0,
) -> SearchPlan:
    models = discover_models(base_url)
    selected = select_model(models, model or DEFAULT_MODEL)
    if not models:
        return fallback_plan(diagnostics, selected)
    schema = {
        "type": "object",
        "properties": {
            "surface_plans": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "surface_id": {"type": "string"},
                        "heavy_families": {"type": "array", "items": {"type": "string", "enum": sorted(ALLOWED_HEAVY)}},
                        "polynomial_degrees": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 4}},
                        "anisotropy_ratios": {"type": "array", "items": {"type": "number", "minimum": 0.3, "maximum": 0.95}},
                        "reason": {"type": "string"},
                    },
                    "required": ["surface_id", "heavy_families", "polynomial_degrees", "anisotropy_ratios", "reason"],
                },
            },
            "notes": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["surface_plans", "notes"],
    }
    system = (
        "Ты управляешь поиском численных моделей для достраивания геологических поверхностей. "
        "Ты не создаёшь значения сетки и не оцениваешь качество на глаз. Выбери только семейства "
        "дополнительных экспериментов из разрешённого списка. Учитывай худшие пространственные folds, "
        "дальность экстраполяции, анизотропию, геометрию реальных пропусков и полезность трансформант потенциальных полей. "
        "Не включай тяжёлую модель без причины. Ответ строго по JSON-схеме."
    )
    prompt = json.dumps({"diagnostics": diagnostics, "allowed": sorted(ALLOWED_HEAVY)}, ensure_ascii=False)
    payload = {
        "model": selected, "system": system, "prompt": prompt,
        "stream": False, "format": schema, "think": False,
        "options": {"temperature": 0.1, "num_ctx": 16384},
    }
    try:
        raw = _request(f"{base_url}/api/generate", payload, timeout=timeout)
        content = raw.get("response", "{}")
        parsed = json.loads(content) if isinstance(content, str) else content
        plans: dict[str, dict[str, Any]] = {}
        valid_ids = {str(r["surface_id"]) for r in diagnostics}
        for row in parsed.get("surface_plans", []):
            sid = str(row.get("surface_id", ""))
            if sid not in valid_ids:
                continue
            families = [str(v) for v in row.get("heavy_families", []) if str(v) in ALLOWED_HEAVY]
            degrees = sorted({max(1, min(4, int(v))) for v in row.get("polynomial_degrees", [2, 3])})
            ratios = sorted({max(0.3, min(0.95, float(v))) for v in row.get("anisotropy_ratios", [0.55, 0.75])})
            plans[sid] = {
                "heavy_families": families,
                "polynomial_degrees": degrees or [2, 3],
                "anisotropy_ratios": ratios or [0.55, 0.75],
                "reason": str(row.get("reason", ""))[:800],
            }
        fallback = fallback_plan(diagnostics, selected)


        for sid, baseline in fallback.surface_plans.items():
            if sid not in plans:
                plans[sid] = baseline
                continue
            merged = plans[sid]
            merged["heavy_families"] = list(dict.fromkeys(
                list(baseline.get("heavy_families", [])) + list(merged.get("heavy_families", []))
            ))
            merged["polynomial_degrees"] = sorted(set(
                list(baseline.get("polynomial_degrees", [])) + list(merged.get("polynomial_degrees", []))
            ))
            merged["anisotropy_ratios"] = sorted(set(
                list(baseline.get("anisotropy_ratios", [])) + list(merged.get("anisotropy_ratios", []))
            ))
        return SearchPlan(selected, "ollama", plans, [str(v)[:1000] for v in parsed.get("notes", [])])
    except Exception:
        return fallback_plan(diagnostics, selected)
