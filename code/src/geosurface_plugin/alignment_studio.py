from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from tkinter import StringVar, BooleanVar, Tk, Text, filedialog, messagebox
from tkinter import ttk
from typing import Any

from .surface_alignment import inspect_stage1_output


class SurfaceAlignmentStudio(Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("GeoSurface — этап 2: увязка поверхностей")
        self.geometry("1180x780")
        self.minsize(1000, 680)
        self.configure(background="#f3f5f4")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self.stage1_dir = StringVar()
        self.output_dir = StringVar()
        self.reference_reviewed = BooleanVar(value=False)
        self.status_text = StringVar(value="Выберите каталог результатов этапа 1")
        self.geometry_text = StringVar(value="Порядок слоёв ещё не определён")

        self.summary: dict[str, Any] | None = None
        self.report: dict[str, Any] | None = None
        self.report_path: Path | None = None
        self.result_dir: Path | None = None
        self.order_ids: list[str] = []

        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.process: subprocess.Popen[str] | None = None
        self.cancel_requested = False

        self._styles()
        self._build()
        self.after(100, self._poll)

    def _styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TFrame", background="#f3f5f4")
        style.configure("Card.TFrame", background="#ffffff")
        style.configure(
            "TLabel",
            background="#f3f5f4",
            foreground="#18342f",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Card.TLabel",
            background="#ffffff",
            foreground="#18342f",
            font=("Segoe UI", 10),
        )
        style.configure(
            "Title.TLabel",
            background="#f3f5f4",
            foreground="#0D3A35",
            font=("Segoe UI Semibold", 20),
        )
        style.configure(
            "Section.TLabel",
            background="#ffffff",
            foreground="#0D3A35",
            font=("Segoe UI Semibold", 12),
        )
        style.configure(
            "Primary.TButton",
            font=("Segoe UI Semibold", 11),
            padding=(18, 10),
        )
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=25)
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 9))
        style.configure("Horizontal.TProgressbar", thickness=16)

    def _build(self) -> None:
        root = ttk.Frame(self, padding=18)
        root.pack(fill="both", expand=True)

        ttk.Label(
            root,
            text="Совместная увязка геологических поверхностей",
            style="Title.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            root,
            text=(
                "Этап 2 работает только с копиями результатов этапа 1 "
                "и не перезаписывает исходные карты."
            ),
        ).pack(anchor="w", pady=(2, 12))

        input_card = ttk.Frame(root, style="Card.TFrame", padding=12)
        input_card.pack(fill="x")
        input_card.columnconfigure(1, weight=1)

        ttk.Label(
            input_card,
            text="Результаты этапа 1",
            style="Card.TLabel",
        ).grid(row=0, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Entry(input_card, textvariable=self.stage1_dir).grid(
            row=0, column=1, sticky="ew", pady=3
        )
        ttk.Button(
            input_card,
            text="Выбрать...",
            command=self._choose_stage1,
        ).grid(row=0, column=2, padx=(8, 0), pady=3)

        ttk.Label(
            input_card,
            text="Каталог этапа 2",
            style="Card.TLabel",
        ).grid(row=1, column=0, sticky="w", padx=(0, 10), pady=3)
        ttk.Entry(input_card, textvariable=self.output_dir).grid(
            row=1, column=1, sticky="ew", pady=3
        )
        ttk.Button(
            input_card,
            text="Выбрать...",
            command=self._choose_output,
        ).grid(row=1, column=2, padx=(8, 0), pady=3)

        row = ttk.Frame(input_card, style="Card.TFrame")
        row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Checkbutton(input_card,
            text="Stage 1 выбран после визуальной проверки: сохранить его структуру",
            variable=self.reference_reviewed).grid(row=3,column=0,columnspan=3,sticky="w",pady=(8,0))

        self.scan_button = ttk.Button(
            row,
            text="Проверить поверхности",
            command=self._scan,
        )
        self.scan_button.pack(side="left")
        ttk.Label(
            row,
            textvariable=self.geometry_text,
            style="Card.TLabel",
        ).pack(side="right")

        order_card = ttk.Frame(root, style="Card.TFrame", padding=12)
        order_card.pack(fill="both", expand=True, pady=(12, 0))

        top = ttk.Frame(order_card, style="Card.TFrame")
        top.pack(fill="x", pady=(0, 7))
        ttk.Label(
            top,
            text="Стратиграфический порядок",
            style="Section.TLabel",
        ).pack(side="left")
        ttk.Label(
            top,
            text="верхний → нижний",
            style="Card.TLabel",
        ).pack(side="left", padx=(10, 0))
        ttk.Button(
            top,
            text="↑",
            width=3,
            command=lambda: self._move(-1),
        ).pack(side="right")
        ttk.Button(
            top,
            text="↓",
            width=3,
            command=lambda: self._move(1),
        ).pack(side="right", padx=(0, 4))

        self.tree = ttk.Treeview(
            order_card,
            columns=("n", "surface", "grid", "uncertainty", "anchors"),
            show="headings",
            height=9,
        )
        for col, title, width in [
            ("n", "№", 45),
            ("surface", "Поверхность", 330),
            ("grid", "Матрица", 130),
            ("uncertainty", "Карта неопределённости", 170),
            ("anchors", "Исходные якоря", 130),
        ]:
            self.tree.heading(col, text=title)
            self.tree.column(
                col,
                width=width,
                anchor="w" if col == "surface" else "center",
            )
        self.tree.pack(fill="both", expand=True)

        action = ttk.Frame(root, style="Card.TFrame", padding=12)
        action.pack(fill="x", pady=(12, 0))

        buttons = ttk.Frame(action, style="Card.TFrame")
        buttons.pack(fill="x")

        self.run_button = ttk.Button(
            buttons,
            text="Увязать поверхности",
            style="Primary.TButton",
            command=self._run,
            state="disabled",
        )
        self.run_button.pack(side="left")

        self.cancel_button = ttk.Button(
            buttons,
            text="Остановить",
            command=self._cancel,
            state="disabled",
        )
        self.cancel_button.pack(side="left", padx=(8, 0))

        self.open_button = ttk.Button(
            buttons,
            text="Открыть результаты",
            command=self._open_results,
            state="disabled",
        )
        self.open_button.pack(side="right")

        self.progress = ttk.Progressbar(
            action,
            orient="horizontal",
            mode="determinate",
            maximum=100,
        )
        self.progress.pack(fill="x", pady=(10, 3))
        ttk.Label(
            action,
            textvariable=self.status_text,
            style="Card.TLabel",
        ).pack(anchor="w")

        log_card = ttk.Frame(root, style="Card.TFrame", padding=12)
        log_card.pack(fill="both", expand=True, pady=(12, 0))

        ttk.Label(
            log_card,
            text="Ход увязки",
            style="Section.TLabel",
        ).pack(anchor="w", pady=(0, 7))

        frame = ttk.Frame(log_card, style="Card.TFrame")
        frame.pack(fill="both", expand=True)

        self.log = Text(
            frame,
            height=8,
            wrap="word",
            font=("Consolas", 9),
            background="#f8faf9",
            foreground="#233833",
            relief="flat",
            borderwidth=0,
        )
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _choose_stage1(self) -> None:
        path = filedialog.askdirectory(title="Каталог результатов этапа 1")
        if path:
            self.stage1_dir.set(path)
            if not self.output_dir.get().strip():
                self.output_dir.set(
                    str(Path(path).resolve().parent / "Этап_2_Увязка")
                )

    def _choose_output(self) -> None:
        path = filedialog.askdirectory(title="Каталог для результатов этапа 2")
        if path:
            self.output_dir.set(path)

    def _scan(self) -> None:
        if self.worker and self.worker.is_alive():
            return

        path = Path(self.stage1_dir.get()).expanduser()
        if not path.is_dir():
            messagebox.showerror(
                "Этап 1",
                "Выберите существующий каталог результатов этапа 1.",
            )
            return

        self.scan_button.configure(state="disabled")
        self.status_text.set("Проверка quality_report.json и GRD...")

        def work() -> None:
            try:
                summary = inspect_stage1_output(path)
                self.events.put(("scan_done", summary))
            except Exception:
                self.events.put(("error", traceback.format_exc()))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _refresh(self) -> None:
        self.tree.delete(*self.tree.get_children())
        if not self.summary:
            return

        by_id = {
            row["surface_id"]: row
            for row in self.summary["surfaces"]
        }

        for pos, sid in enumerate(self.order_ids, 1):
            row = by_id[sid]
            self.tree.insert(
                "",
                "end",
                iid=sid,
                values=(
                    pos,
                    row["title"],
                    row["grid"],
                    "есть" if row["uncertainty_map"] else "нет",
                    "есть" if row["source"] else "нет",
                ),
            )

        self.geometry_text.set(
            f"Слоёв: {len(self.order_ids)} | "
            f"порядок: {self.summary.get('order_source')}"
        )

    def _move(self, shift: int) -> None:
        selected = self.tree.selection()
        if not selected:
            return

        sid = selected[0]
        i = self.order_ids.index(sid)
        j = i + shift

        if j < 0 or j >= len(self.order_ids):
            return

        self.order_ids[i], self.order_ids[j] = (
            self.order_ids[j],
            self.order_ids[i],
        )
        self._refresh()
        self.tree.selection_set(sid)

    @staticmethod
    def _report_snapshot(output: Path) -> dict[Path, int]:
        snapshot: dict[Path, int] = {}
        if not output.exists():
            return snapshot

        try:
            candidates = list(output.rglob("alignment_report.json"))
        except Exception:
            return snapshot

        for path in candidates:
            try:
                resolved = path.resolve()
                snapshot[resolved] = path.stat().st_mtime_ns
            except Exception:
                pass
        return snapshot

    @staticmethod
    def _resolve_report_hint(raw_value: str, output: Path) -> Path | None:
        raw_value = raw_value.strip().strip('"').strip("'")
        if not raw_value:
            return None

        candidate = Path(raw_value).expanduser()
        if candidate.is_absolute():
            return candidate.resolve()

        direct = (Path.cwd() / candidate).resolve()
        if direct.is_file():
            return direct

        under_output = (output / candidate).resolve()
        if under_output.is_file():
            return under_output

        return direct

    @staticmethod
    def _find_current_report(
        output: Path,
        hinted_path: Path | None,
        before_snapshot: dict[Path, int],
    ) -> Path | None:
        if hinted_path is not None and hinted_path.is_file():
            return hinted_path.resolve()

        candidates: list[Path] = []
        try:
            candidates.extend(output.rglob("alignment_report.json"))
        except Exception:
            pass

        if not candidates:
            return None

        current_run: list[Path] = []
        for path in candidates:
            try:
                resolved = path.resolve()
                current_mtime = path.stat().st_mtime_ns
                old_mtime = before_snapshot.get(resolved)
                if old_mtime is None or current_mtime != old_mtime:
                    current_run.append(resolved)
            except Exception:
                pass

        if current_run:
            return max(
                current_run,
                key=lambda p: p.stat().st_mtime_ns,
            )

        return None

    def _run(self) -> None:
        if not self.summary or (self.worker and self.worker.is_alive()):
            return

        stage1 = Path(self.stage1_dir.get()).expanduser().resolve()
        output = (
            Path(self.output_dir.get()).expanduser().resolve()
            if self.output_dir.get().strip()
            else stage1.parent / "Этап_2_Увязка"
        )
        output.mkdir(parents=True, exist_ok=True)

        self.cancel_requested = False
        self.report = None
        self.report_path = None
        self.result_dir = None

        self.progress.configure(value=0)
        self.log.delete("1.0", "end")
        self.run_button.configure(state="disabled")
        self.scan_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.open_button.configure(state="disabled")
        self.status_text.set("Запуск отдельного процесса увязки...")

        before_snapshot = self._report_snapshot(output)

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "geosurface_plugin.surface_alignment",
            "--stage1-dir",
            str(stage1),
            "--output-dir",
            str(output),
            "--order",
            ",".join(self.order_ids),
        ]
        if self.reference_reviewed.get():cmd.append("--reference-reviewed")

        env = os.environ.copy()
        src = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = (
            src
            + (
                os.pathsep + env["PYTHONPATH"]
                if env.get("PYTHONPATH")
                else ""
            )
        )
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        def work() -> None:
            process_output: list[str] = []
            hinted_report_path: Path | None = None

            try:
                creationflags = 0
                if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
                    creationflags = subprocess.CREATE_NO_WINDOW

                self.process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    creationflags=creationflags,
                )

                assert self.process.stdout is not None

                for line in self.process.stdout:
                    text = line.rstrip("\r\n")
                    if not text:
                        continue

                    process_output.append(text)
                    if len(process_output) > 300:
                        process_output = process_output[-300:]

                    if text.startswith("[PROGRESS]|"):
                        parts = text.split("|", 3)
                        if len(parts) == 4:
                            try:
                                done = int(parts[1])
                                total = int(parts[2])
                                msg = parts[3]
                                self.events.put(
                                    ("progress", (done, total, msg))
                                )
                            except Exception:
                                self.events.put(("log", text))
                    elif text.startswith("[LOG]|"):
                        self.events.put(("log", text.split("|", 1)[1]))
                    elif text.startswith("REPORT_JSON="):
                        raw_report = text.split("=", 1)[1]
                        hinted_report_path = self._resolve_report_hint(
                            raw_report,
                            output,
                        )
                        self.events.put(
                            ("log", f"Отчёт процесса: {raw_report}")
                        )
                    else:
                        self.events.put(("log", text))

                code = self.process.wait()

                if self.cancel_requested:
                    self.events.put(("cancelled", None))
                    return

                if code != 0:
                    tail = "\n".join(process_output[-50:]).strip()
                    if tail:
                        raise RuntimeError(
                            "Процесс этапа 2 завершился с ошибкой "
                            f"(код {code}).\n\nПоследний вывод процесса:\n{tail}"
                        )
                    raise RuntimeError(
                        f"Процесс этапа 2 завершился с кодом {code}"
                    )

                report_path = self._find_current_report(
                    output,
                    hinted_report_path,
                    before_snapshot,
                )

                if report_path is None or not report_path.is_file():
                    tail = "\n".join(process_output[-50:]).strip()
                    details = (
                        f"\n\nПоследний вывод процесса:\n{tail}"
                        if tail
                        else ""
                    )
                    raise FileNotFoundError(
                        "Этап 2 завершился, но новый alignment_report.json "
                        "не найден. Проверены REPORT_JSON и каталоги "
                        f"внутри:\n{output}{details}"
                    )

                report = json.loads(
                    report_path.read_text(encoding="utf-8-sig")
                )
                self.events.put(
                    (
                        "run_done",
                        {
                            "report": report,
                            "report_path": str(report_path),
                            "result_dir": str(report_path.parent),
                        },
                    )
                )

            except Exception:
                if self.cancel_requested:
                    self.events.put(("cancelled", None))
                else:
                    self.events.put(("error", traceback.format_exc()))
            finally:
                self.process = None

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _cancel(self) -> None:
        if self.process is None:
            return

        self.cancel_requested = True
        try:
            self.process.terminate()
        except Exception:
            pass
        self.status_text.set("Остановка расчёта...")

    def _open_results(self) -> None:
        if not self.report:
            return

        html_value = self.report.get("report_html")
        html: Path | None = None

        if html_value:
            candidate = Path(str(html_value)).expanduser()
            if candidate.is_absolute():
                html = candidate
            elif self.result_dir is not None:
                html = self.result_dir / candidate
            else:
                html = candidate

        if html is None or not html.is_file():
            if self.result_dir is not None:
                fallback = self.result_dir / "index.html"
                if fallback.is_file():
                    html = fallback

        if html is None or not html.is_file():
            messagebox.showerror(
                "Результаты",
                "Не найден index.html этапа 2",
            )
            return

        try:
            if os.name == "nt":
                os.startfile(str(html))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(html)])
            else:
                subprocess.Popen(["xdg-open", str(html)])
        except Exception as exc:
            messagebox.showerror("Результаты", str(exc))

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()

                if kind == "scan_done":
                    self.summary = payload
                    self.order_ids = list(payload["ordered_ids"])
                    self._refresh()
                    self.scan_button.configure(state="normal")
                    self.run_button.configure(state="normal")
                    self.status_text.set(
                        "Карты этапа 1 найдены; пригодность проверяется при запуске увязки"
                    )

                elif kind == "progress":
                    done, total, msg = payload
                    self.progress.configure(
                        value=100 * done / max(total, 1)
                    )
                    self.status_text.set(msg)

                elif kind == "log":
                    self.log.insert("end", str(payload) + "\n")
                    self.log.see("end")

                elif kind == "run_done":
                    self.report = payload["report"]
                    self.report_path = Path(payload["report_path"])
                    self.result_dir = Path(payload["result_dir"])

                    self.progress.configure(value=100)
                    self.scan_button.configure(state="normal")
                    self.run_button.configure(state="normal")
                    self.cancel_button.configure(state="disabled")
                    self.open_button.configure(state="normal")

                    before = self.report.get("alignment", {}).get(
                        "before", {}
                    )
                    after = self.report.get("alignment", {}).get(
                        "after", {}
                    )
                    applied = self.report.get("alignment", {}).get(
                        "applied"
                    )

                    soft_before = before.get("soft_anomalies", 0)
                    soft_after = after.get("soft_anomalies", 0)
                    shrink = self.report.get("alignment", {}).get("shrink_factor", 0.0)

                    closure_gate = self.report.get("alignment", {}).get("closure_gate", {})
                    if self.report.get('schema') in ('geosurface.surface_alignment.v18','geosurface.surface_alignment.v20'):
                        from .alignment_report import status_text
                        self.status_text.set(status_text(self.report['alignment']))
                    elif self.report.get('alignment',{}).get('no_alignment_required'):
                        self.status_text.set('Увязка не требуется: жёстких межслойных нарушений уже нет. Проверьте геологическую достоверность прогноза.')
                    elif closure_gate.get("hard_repair_passed"):
                        self.status_text.set(
                            "Локальная коррекция выполнена: "
                            f"чрезмерные мощности {before.get('extreme_thickness', 0)} → {after.get('extreme_thickness', 0)}, "
                            f"пересечения {before.get('crossings', 0)} → {after.get('crossings', 0)}. "
                            "Текстура Stage 1 требует геологической проверки."
                        )
                    elif closure_gate.get("passed"):
                        self.status_text.set(
                            "Готово: критерии этапа 2 выполнены; "
                            f"пересечения {before.get('crossings', 0)} → {after.get('crossings', 0)}; "
                            f"межслойные аномалии {soft_before} → {soft_after}; "
                            "READY FOR STAGE 3"
                        )
                    else:
                        self.status_text.set(
                            ("УВЯЗКА ОТКЛОНЕНА, результат не получен: пересечения "
                             if not applied else "Увязка требует проверки: пересечения ") +
                            f"{before.get('crossings', 0)} → {after.get('crossings', 0)}; "
                            f"межслойные аномалии {soft_before} → {soft_after}. "
                            "Причины перечислены в alignment_report.json"
                        )

                    self.log.insert(
                        "end",
                        f"Результаты: {self.result_dir}\n",
                    )
                    self.log.see("end")

                elif kind == "cancelled":
                    self.scan_button.configure(state="normal")
                    self.run_button.configure(
                        state="normal" if self.summary else "disabled"
                    )
                    self.cancel_button.configure(state="disabled")
                    self.open_button.configure(state="disabled")
                    self.status_text.set("Этап 2 остановлен пользователем")
                    self.log.insert("end", "Расчёт остановлен пользователем.\n")
                    self.log.see("end")

                elif kind == "error":
                    self.scan_button.configure(state="normal")
                    self.run_button.configure(
                        state="normal" if self.summary else "disabled"
                    )
                    self.cancel_button.configure(state="disabled")
                    self.open_button.configure(state="disabled")
                    self.status_text.set("Этап 2 завершился с ошибкой")

                    error_text = str(payload) if payload else "Неизвестная ошибка"
                    self.log.insert("end", error_text + "\n")
                    self.log.see("end")

                    lines = [line for line in error_text.splitlines() if line.strip()]
                    short_error = lines[-1] if lines else "Неизвестная ошибка"
                    messagebox.showerror("Ошибка", short_error)

        except queue.Empty:
            pass

        self.after(100, self._poll)

    def _on_close(self) -> None:
        if self.process is not None:
            if not messagebox.askyesno(
                "Завершение",
                "Увязка выполняется. Остановить расчёт и закрыть приложение?",
            ):
                return

            self.cancel_requested = True
            try:
                self.process.terminate()
            except Exception:
                pass

        self.destroy()


def main() -> None:
    app = SurfaceAlignmentStudio()
    app.mainloop()


if __name__ == "__main__":
    main()
