from __future__ import annotations

import json
import os
import queue
import threading
import traceback
import webbrowser
import subprocess
from pathlib import Path
from tkinter import BooleanVar, StringVar, Tk, filedialog, messagebox
from tkinter import ttk
from typing import Any

import numpy as np

from .grid_data import GridHeader, GridRecord, choose_target_header, read_grd, save_project, scan_grids
from .local_agent import DEFAULT_MODEL, discover_models, select_model
from . import ENGINE_BUILD
from .reconstruction_engine import SCHEMA, Settings, run_project


class SurfaceCompletionStudio(Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Заполнение структурных поверхностей")
        self.geometry("1320x850")
        self.minsize(1120, 720)
        self.configure(background="#f3f5f4")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.surface_dir = StringVar()
        self.transform_dir = StringVar()
        self.output_dir = StringVar()
        self.use_gpu = BooleanVar(value=False)
        self.use_qwen = BooleanVar(value=False)
        self.qwen_model = StringVar(value=DEFAULT_MODEL)
        self.geometry_text = StringVar(value="Матрица результата ещё не определена")
        self.runtime_text = StringVar(value="Проверка вычислительной среды...")
        self.status_text = StringVar(value="Выберите папки с исходными данными")

        self.surface_records: list[GridRecord] = []
        self.transform_records: list[GridRecord] = []
        self.invalid_inputs: list[dict] = []
        self.report: dict[str, Any] | None = None
        self.project_file: Path | None = None
        self.worker: threading.Thread | None = None
        self.cancel_event = threading.Event()
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()

        self._configure_styles()
        self._build_ui()
        self.after(150, lambda: self._append_log(f"Активный механизм: {ENGINE_BUILD}; модуль: {Path(__file__).resolve()}"))
        self.after(100, self._poll_events)
        self.after(250, self._detect_runtime)

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#f3f5f4")
        style.configure("Card.TFrame", background="#ffffff")
        style.configure("TLabel", background="#f3f5f4", foreground="#18342f", font=("Segoe UI", 10))
        style.configure("Card.TLabel", background="#ffffff", foreground="#18342f", font=("Segoe UI", 10))
        style.configure("Title.TLabel", background="#f3f5f4", foreground="#0D3A35", font=("Segoe UI Semibold", 20))
        style.configure("Subtitle.TLabel", background="#f3f5f4", foreground="#52645f", font=("Segoe UI", 10))
        style.configure("Section.TLabel", background="#ffffff", foreground="#0D3A35", font=("Segoe UI Semibold", 12))
        style.configure("Primary.TButton", font=("Segoe UI Semibold", 11), padding=(18, 10))
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=25)
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 9))
        style.configure("Horizontal.TProgressbar", thickness=16)

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=18)
        root.pack(fill="both", expand=True)

        ttk.Label(root, text="Заполнение структурных поверхностей", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            root,
            text=("Плагин обучается на известных ячейках структурных GRD и использует уже рассчитанные "
                  "трансформанты потенциальных полей для заполнения пропусков во всей матрице."),
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 14))

        input_card = ttk.Frame(root, style="Card.TFrame", padding=14)
        input_card.pack(fill="x")
        input_card.columnconfigure(1, weight=1)
        ttk.Label(input_card, text="Исходные данные", style="Section.TLabel").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 9))

        self._folder_row(input_card, 1, "Структурные поверхности с пропусками", self.surface_dir, self._choose_surfaces)
        self._folder_row(input_card, 2, "Рассчитанные трансформанты полей", self.transform_dir, self._choose_transforms)
        self._folder_row(input_card, 3, "Каталог результатов", self.output_dir, self._choose_output)

        button_row = ttk.Frame(input_card, style="Card.TFrame")
        button_row.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        self.scan_button = ttk.Button(button_row, text="Проверить данные", command=self._start_scan)
        self.scan_button.pack(side="left")
        ttk.Label(button_row, textvariable=self.geometry_text, style="Card.TLabel").pack(side="left", padx=16)
        ttk.Label(button_row, textvariable=self.runtime_text, style="Card.TLabel").pack(side="right")

        panes = ttk.Panedwindow(root, orient="horizontal")
        panes.pack(fill="both", expand=True, pady=(12, 0))
        surfaces_card = ttk.Frame(panes, style="Card.TFrame", padding=12)
        transforms_card = ttk.Frame(panes, style="Card.TFrame", padding=12)
        panes.add(surfaces_card, weight=1)
        panes.add(transforms_card, weight=1)

        ttk.Label(surfaces_card, text="Структурные поверхности", style="Section.TLabel").pack(anchor="w", pady=(0, 7))
        self.surface_tree = self._make_tree(
            surfaces_card,
            ("file", "grid", "cell", "known", "gaps"),
            {"file": "Файл", "grid": "Матрица", "cell": "Ячейка, м", "known": "Известно", "gaps": "Пропуски"},
            {"file": 220, "grid": 90, "cell": 80, "known": 85, "gaps": 95},
        )

        ttk.Label(transforms_card, text="Трансформанты потенциальных полей", style="Section.TLabel").pack(anchor="w", pady=(0, 7))
        self.transform_tree = self._make_tree(
            transforms_card,
            ("file", "grid", "cell", "coverage", "target"),
            {"file": "Файл", "grid": "Матрица", "cell": "Ячейка, м", "coverage": "Покрытие", "target": "Опорная"},
            {"file": 220, "grid": 90, "cell": 80, "coverage": 85, "target": 70},
        )

        action_card = ttk.Frame(root, style="Card.TFrame", padding=12)
        action_card.pack(fill="x", pady=(12, 0))
        top = ttk.Frame(action_card, style="Card.TFrame")
        top.pack(fill="x")
        self.run_button = ttk.Button(
            top, text="Проверить и заполнить поверхности", style="Primary.TButton",
            command=self._start_run, state="disabled",
        )
        self.run_button.pack(side="left")
        self.cancel_button = ttk.Button(top, text="Остановить", command=self._cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=(8, 0))
        self.open_button = ttk.Button(top, text="Открыть результаты", command=self._open_results, state="disabled")
        self.open_button.pack(side="right")
        ttk.Label(top,text="Совместный прогноз · кэш данных",style="Card.TLabel").pack(side="right",padx=12)

        self.progress = ttk.Progressbar(action_card, orient="horizontal", mode="determinate")
        self.progress.pack(fill="x", pady=(10, 3))
        ttk.Label(action_card, textvariable=self.status_text, style="Card.TLabel").pack(anchor="w")

        results = ttk.Panedwindow(root, orient="horizontal")
        results.pack(fill="both", expand=True, pady=(12, 0))
        result_card = ttk.Frame(results, style="Card.TFrame", padding=12)
        log_card = ttk.Frame(results, style="Card.TFrame", padding=12)
        results.add(result_card, weight=3)
        results.add(log_card, weight=2)

        ttk.Label(result_card, text="Результат проверки экстраполяции", style="Section.TLabel").pack(anchor="w", pady=(0, 7))
        self.result_tree = self._make_tree(
            result_card,
            ("surface", "filled", "p80", "p95", "r2", "gain", "refine", "quality"),
            {
                "surface": "Поверхность", "filled": "Заполнено", "p80": "норм. P80",
                "p95": "норм. P95", "r2": "R²", "gain": "Прирост полей",
                "refine": "Уточнение", "quality": "Итог",
            },
            {"surface": 125, "filled": 90, "p80": 80, "p95": 80, "r2": 65, "gain": 100, "refine": 105, "quality": 125},
        )
        self.result_tree.bind("<Double-1>", lambda _event: self._open_selected_map())

        ttk.Label(log_card, text="Ход расчёта", style="Section.TLabel").pack(anchor="w", pady=(0, 7))
        text_frame = ttk.Frame(log_card, style="Card.TFrame")
        text_frame.pack(fill="both", expand=True)
        self.log_text = __import__("tkinter").Text(
            text_frame, height=10, wrap="word", font=("Consolas", 9),
            background="#f8faf9", foreground="#233833", relief="flat", borderwidth=0,
        )
        scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _folder_row(self, parent: ttk.Frame, row: int, label: str, variable: StringVar, command) -> None:
        ttk.Label(parent, text=label, style="Card.TLabel").grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=3)
        ttk.Button(parent, text="Выбрать...", command=command).grid(row=row, column=2, padx=(8, 0), pady=3)

    def _make_tree(self, parent, columns, titles, widths):
        frame = ttk.Frame(parent, style="Card.TFrame")
        frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=columns, show="headings")
        for col in columns:
            tree.heading(col, text=titles[col])
            tree.column(col, width=widths[col], minwidth=55, anchor="w" if col in {"file", "surface", "quality"} else "center")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        return tree

    def _choose_surfaces(self) -> None:
        path = filedialog.askdirectory(title="Папка со структурными поверхностями")
        if path:
            self.surface_dir.set(path)
            if not self.output_dir.get():
                self.output_dir.set(str(Path(path).resolve().parent / "Результат_восстановления"))

    def _choose_transforms(self) -> None:
        path = filedialog.askdirectory(title="Папка с трансформантами потенциальных полей")
        if path:
            self.transform_dir.set(path)

    def _choose_output(self) -> None:
        path = filedialog.askdirectory(title="Каталог результатов")
        if path:
            self.output_dir.set(path)

    def _detect_runtime(self) -> None:
        self.runtime_text.set("v19 · совместный расчёт на CPU")

    def _start_scan(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        surfaces = Path(self.surface_dir.get()).expanduser()
        transforms = Path(self.transform_dir.get()).expanduser()
        if not surfaces.is_dir() or not transforms.is_dir():
            messagebox.showerror("Исходные данные", "Выберите существующие папки с поверхностями и трансформантами.")
            return
        self.scan_button.configure(state="disabled")
        self.run_button.configure(state="disabled")
        self.status_text.set("Чтение GRD и проверка матриц...")
        self.progress.configure(value=0, maximum=100)

        def work() -> None:
            try:
                invalid = []
                surface_records = scan_grids(surfaces, progress=lambda i, n, m: self.events.put(("scan_progress", (i, n, m))), invalid=invalid)
                transform_records = scan_grids(transforms, progress=lambda i, n, m: self.events.put(("scan_progress", (i, n, m))), invalid=invalid)
                for i, row in enumerate(surface_records):
                    row.role = "surface"
                    row.order = i
                for row in transform_records:
                    row.role = "auxiliary"
                    row.order = 999
                self.events.put(("scan_done", (surface_records, transform_records, invalid)))
            except Exception:
                self.events.put(("error", traceback.format_exc()))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _target_record(self) -> GridRecord:
        if not self.transform_records:
            raise ValueError("Не найдено ни одного трансформанта")
        groups: dict[tuple[Any, ...], list[GridRecord]] = {}
        for row in self.transform_records:
            h = row.header
            key = (h.nx, h.ny, round(h.xmin, 5), round(h.xmax, 5), round(h.ymin, 5), round(h.ymax, 5))
            groups.setdefault(key, []).append(row)
        ranked = sorted(groups.values(), key=lambda g: (len(g), -abs(g[0].header.dx * g[0].header.dy), g[0].header.cell_count), reverse=True)
        return ranked[0][0]

    def _validate_scan(self) -> list[str]:
        warnings: list[str] = []
        warnings.extend(f"Повреждён входной GRD: {row['name']}: {row['error']}" for row in self.invalid_inputs)
        if not self.surface_records:
            raise ValueError("В папке поверхностей не найдено читаемых GRD")
        if not self.transform_records:
            raise ValueError("В папке трансформант не найдено читаемых GRD")
        target = self._target_record().header
        for row in self.surface_records:
            if row.finite_cells < 500:
                warnings.append(f"{row.name}: слишком мало известных ячеек ({row.finite_cells})")
            if row.missing_cells == 0:
                warnings.append(f"{row.name}: пропусков нет, файл будет скопирован без обучения")
        for row in self.transform_records:
            if row.finite_fraction < 0.95:
                warnings.append(f"{row.name}: покрытие трансформанта {100*row.finite_fraction:.1f}%")
        common = sum(1 for row in self.transform_records if row.header == target)
        if common < len(self.transform_records):
            warnings.append("Часть трансформантов имеет другую геометрию и будет приведена к опорной матрице")
        return warnings

    def _refresh_scan_tables(self) -> None:
        for tree in (self.surface_tree, self.transform_tree):
            tree.delete(*tree.get_children())
        target = self._target_record() if self.transform_records else None
        for row in self.surface_records:
            h = row.header
            self.surface_tree.insert("", "end", values=(
                row.name, f"{h.nx}×{h.ny}", f"{abs(h.dx):.3g}×{abs(h.dy):.3g}",
                f"{100*row.finite_fraction:.1f}%", f"{row.missing_cells:,}".replace(",", " "),
            ))
        for row in self.transform_records:
            h = row.header
            self.transform_tree.insert("", "end", values=(
                row.name, f"{h.nx}×{h.ny}", f"{abs(h.dx):.3g}×{abs(h.dy):.3g}",
                f"{100*row.finite_fraction:.1f}%", "Да" if target and row.path == target.path else "",
            ))
        if target:
            h = target.header
            self.geometry_text.set(
                f"Итоговая матрица: {h.nx}×{h.ny}; ячейка {abs(h.dx):.3g}×{abs(h.dy):.3g} м; "
                f"X {h.xmin:.3f}…{h.xmax:.3f}; Y {h.ymin:.3f}…{h.ymax:.3f}"
            )

    def _build_project(self) -> Path:
        output = Path(self.output_dir.get()).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        target = self._target_record()
        records = self.surface_records + self.transform_records
        settings = Settings(
            use_ollama=bool(self.use_qwen.get()),
            ollama_model=self.qwen_model.get().strip() or DEFAULT_MODEL,
            use_gpu_automatically=bool(self.use_gpu.get()),
            enable_neural_candidate=True,
            apply_stratigraphy=False,
            max_features=min(24, max(8, len(self.transform_records))),
            max_training_samples=180000,
            validation_max_dim=460,
            model_max_dim=1050,
            full_resolution_refinement=True,
            persistent_champion_vault_enabled=False,
            refinement_max_features=12,
            refinement_max_samples=180000,
        )
        project = {
            "schema": SCHEMA,
            "input_dir": str(Path(self.surface_dir.get()).expanduser().resolve().parent),
            "surface_dir": str(Path(self.surface_dir.get()).expanduser().resolve()),
            "transform_dir": str(Path(self.transform_dir.get()).expanduser().resolve()),
            "output_dir": str(output),
            "files": [row.to_dict() for row in records],
            "scan_invalid_inputs": self.invalid_inputs,
            "target": {"mode": "reference", "reference": target.path},
            "settings": settings.__dict__,
        }
        project_file = output / "surface_completion_project.json"
        save_project(project_file, project)
        return project_file

    def _start_run(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        try:
            warnings = self._validate_scan()
            self.project_file = self._build_project()
        except Exception as exc:
            messagebox.showerror("Запуск", str(exc))
            return
        if warnings:
            text = "\n".join(f"• {v}" for v in warnings[:12])
            if not messagebox.askyesno("Предупреждения по данным", text + "\n\nПродолжить расчёт?"):
                return
        self.cancel_event.clear()
        self.run_button.configure(state="disabled")
        self.scan_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.open_button.configure(state="disabled")
        self.result_tree.delete(*self.result_tree.get_children())
        self.log_text.delete("1.0", "end")
        self.progress.configure(value=0, maximum=100)
        self.status_text.set("Подготовка пространственной проверки...")

        def work() -> None:
            try:
                report = run_project(
                    self.project_file,
                    progress=lambda done, total, msg: self.events.put(("progress", (done, total, msg))),
                    log=lambda msg: self.events.put(("log", msg)),
                    cancel_flag=self.cancel_event.is_set,
                )
                self.events.put(("run_done", report))
            except Exception:
                self.events.put(("error", traceback.format_exc()))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _cancel(self) -> None:
        self.cancel_event.set()
        self.status_text.set("Остановка после завершения текущего численного шага...")

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "runtime":
                    models = payload["models"]
                    self.qwen_model.set(payload["model"])
                    qwen = payload["model"] if models else "Ollama недоступен"
                    self.runtime_text.set(f"GPU: {payload['gpu']} | Qwen: {qwen}")
                elif kind == "scan_progress":
                    i, n, msg = payload
                    self.progress.configure(value=100 * i / max(n, 1))
                    self.status_text.set(msg)
                elif kind == "scan_done":
                    self.surface_records, self.transform_records, self.invalid_inputs = payload
                    self._refresh_scan_tables()
                    warnings = self._validate_scan()
                    for warning in warnings:
                        self._append_log(warning)
                    self.scan_button.configure(state="normal")
                    self.run_button.configure(state="normal")
                    self.progress.configure(value=100)
                    self.status_text.set(
                        f"Найдено поверхностей: {len(self.surface_records)}; трансформантов: {len(self.transform_records)}"
                        + (f"; предупреждений: {len(warnings)}" if warnings else "; данные готовы")
                    )
                elif kind == "progress":
                    done, total, msg = payload
                    self.progress.configure(value=100 * done / max(total, 1))
                    self.status_text.set(msg)
                elif kind == "log":
                    self.log_text.insert("end", str(payload) + "\n")
                    self.log_text.see("end")
                elif kind == "run_done":
                    self.report = payload
                    self._show_report(payload)
                    self.run_button.configure(state="normal")
                    self.scan_button.configure(state="normal")
                    self.cancel_button.configure(state="disabled")
                    self.open_button.configure(state="normal")
                    self.progress.configure(value=100)
                    acceptance = payload.get("spatial_acceptance", {})
                    self.status_text.set(
                        "Готово: Stage 1 допущен к Stage 2; проверьте карты" if acceptance.get("ready_for_stage_2")
                        else f"НЕ ПРИНЯТО для Stage 2: {acceptance.get('reason', 'см. отчёт')}"
                    )
                elif kind == "error":
                    self.worker = None
                    self.scan_button.configure(state="normal")
                    self.run_button.configure(state="normal" if self.surface_records and self.transform_records else "disabled")
                    self.cancel_button.configure(state="disabled")
                    self.status_text.set("Расчёт завершился с ошибкой")
                    self.log_text.insert("end", payload + "\n")
                    self.log_text.see("end")
                    messagebox.showerror("Ошибка", payload.splitlines()[-1] if payload else "Неизвестная ошибка")
        except queue.Empty:
            pass
        self.after(100, self._poll_events)

    def _show_report(self, report: dict[str, Any]) -> None:
        self.result_tree.delete(*self.result_tree.get_children())
        for row in report.get("surfaces", []):
            metrics = row.get("validation", {})
            exp = row.get("field_experiment", {})
            gain = exp.get("transform_gain_percent")
            refinement = row.get("masked_extrapolation_refinement", {})
            refine_gain = refinement.get("validation_gain_percent")
            refine_text = "общая пачка" if report.get('method','').startswith('joint_') else "не принято"
            if refinement.get("applied"):
                refine_text = f"+{float(refine_gain or 0.0):.1f}%"
            self.result_tree.insert("", "end", iid=row.get("surface_id", ""), values=(
                row.get("title", ""),
                f"{int(row.get('predicted_cells', 0)):,}".replace(",", " "),
                self._fmt(metrics.get("normalized_p80")), self._fmt(metrics.get("normalized_p95")),
                self._fmt(metrics.get("r2")),
                "—" if gain is None else f"{gain:+.1f}%",
                refine_text,
                row.get("quality", ""),
            ))

    def _append_log(self, text: str) -> None:
        try:
            self.log_text.insert("end", str(text) + "\n")
            self.log_text.see("end")
        except Exception:
            pass

    @staticmethod
    def _fmt(value: Any) -> str:
        try:
            return f"{float(value):.3f}"
        except Exception:
            return "—"

    def _open_results(self) -> None:
        if not self.report:
            messagebox.showinfo("Результаты", "Сначала выполните расчёт.")
            return
        output_path = Path(self.report.get("output_dir") or self.output_dir.get()).expanduser().resolve()
        report_value = self.report.get("report_html")
        html = Path(report_value).expanduser().resolve() if report_value else (output_path / "index.html").resolve()
        if not html.is_file():
            messagebox.showerror(
                "Результаты",
                f"Локальный отчёт не найден:\n{html}\n\n"
                f"Каталог результатов:\n{output_path}",
            )
            return
        try:
            if os.name == "nt":
                import ctypes
                result = ctypes.windll.shell32.ShellExecuteW(
                    None, "open", str(html), None, str(html.parent), 1
                )
                if int(result) <= 32:
                    raise OSError(f"ShellExecuteW returned {result}")
            else:
                subprocess.Popen(["xdg-open", str(html)])
        except Exception as exc:
            messagebox.showerror(
                "Результаты",
                f"Не удалось открыть конкретный файл отчёта:\n{html}\n\n{exc}",
            )

    def _open_selected_map(self) -> None:
        if not self.report:
            return
        selection = self.result_tree.selection()
        if not selection:
            return
        sid = selection[0]
        for row in self.report.get("surfaces", []):
            if row.get("surface_id") == sid:
                path = Path(row.get("preview", ""))
                if path.exists():
                    os.startfile(path) if os.name == "nt" else webbrowser.open(path.as_uri())
                return

    def _on_close(self) -> None:
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("Завершение", "Расчёт выполняется. Остановить его и закрыть приложение?"):
                return
            self.cancel_event.set()
        self.destroy()


def main() -> None:
    app = SurfaceCompletionStudio()
    app.mainloop()


if __name__ == "__main__":
    main()
