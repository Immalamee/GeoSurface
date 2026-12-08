"""Portable Stage 2 report: completion is separate from prediction confidence."""
from html import escape
from pathlib import Path


def status_text(alignment):
    gate=alignment.get('closure_gate',{})
    if not gate.get('passed'):
        return 'Увязка заблокирована: '+gate.get('reason','см. проверки')
    message=('Пачка проверена, изменения не требуются' if alignment.get('no_alignment_required')
             else 'Увязка выполнена, ограничения прогнозной области соблюдены')
    if gate.get('input_warnings'):message+='; сохранены предупреждения по исходным данным'
    return message+' · '+gate['status']


def render_report(report):
    a=report['alignment'];gate=a['closure_gate'];before=a['before'];after=a['after']
    safe=lambda value:escape(str(value))
    checks=''.join(f'<tr><td>{safe(k)}</td><td>{"пройдено" if v else "НЕ ПРОЙДЕНО"}</td></tr>'
                   for k,v in gate['checks'].items())
    warnings=''.join(f'<tr><td>{safe(w.get("upper",""))} → {safe(w.get("lower",""))}</td>'
        f'<td>{safe(w.get("negative_thickness",0))}</td><td>{safe(w.get("below_minimum",0))}</td>'
        f'<td>{safe(w.get("above_maximum",0))}</td><td>{safe(w["kind"])}</td></tr>' for w in gate.get('input_warnings',[]))
    metric_rows=''.join(f'<tr><td>{label}</td><td>{before[key]}</td><td>{after[key]}</td></tr>' for key,label in
        [('crossings','Пересечения в прогнозе'),('floor_violations','Ниже принятого минимума мощности'),
         ('extreme_thickness','Выше принятого максимума мощности')])
    statistical_rows=''.join(f'<tr><td>{safe(p["upper"])} → {safe(p["lower"])}</td><td>{p.get("statistical_ceiling",p["ceiling"]):.6g}</td><td>{p["ceiling"]:.6g}</td><td>{p.get("statistical_extremes_before",0)}</td><td>{p.get("statistical_extremes_after",0)}</td></tr>'
                            for p in report['intervals'] if p.get('statistical_ceiling') is not None)
    rows=[];images=[]
    for s in report['surfaces']:
        name=Path(s['aligned_map']).name
        rows.append(f'<tr><td>{safe(s["title"])}</td><td>{s["changed_cells"]}</td>'
            f'<td>{s["max_correction"]:.6g}</td><td>{s["known_cells_changed"]}</td>'
            f'<td><a href="maps_aligned/{safe(name)}">GRD</a></td></tr>')
        images.append(f'<details><summary>{safe(s["title"])}</summary><img loading="lazy" src="{safe(s["preview_rel"])}"></details>')
    for p in report['intervals']:
        images.append(f'<details><summary>Мощность: {safe(p["upper"])} → {safe(p["lower"])}</summary>'
            f'<img loading="lazy" src="{safe(p["preview_rel"])}"></details>')
        if p.get('preview_zoom_rel'):
            images.append(f'<details><summary>Локальная поправка, исходный шаг: {safe(p["upper"])} → {safe(p["lower"])}</summary>'
                f'<img loading="lazy" src="{safe(p["preview_zoom_rel"])}"></details>')
    return f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>GeoSurface — Stage 2 v20</title>
    <style>body{{font:16px Segoe UI,Arial;color:#24312e;background:#fff;margin:30px;max-width:1600px}}
    td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}table{{border-collapse:collapse;width:100%}}
    img{{width:100%}}details{{margin:12px 0}}.status{{padding:18px;background:{'#edf5ef' if gate['passed'] else '#fff0e8'};font-weight:600}}
    </style></head><body><h1>Stage 2: завершение увязки</h1>
    <p class="status">{safe(status_text(a))}</p><p>Статус: <strong>{safe(gate['status'])}</strong>.</p>
    <p><a href="comparisons.html"><strong>Открыть сравнения: Stage 1 слева / Stage 2 справа</strong></a></p>
    <p>Численные проверки мощности учитывают точность двух исходных float32 отметок.
    Режим проверенного пользователем Stage 1 сохраняет его текстуру, сравнивает новые артефакты с исходной пачкой
    и отдельно сохраняет предупреждения абсолютного детектора.</p>
    <p>Финальный статус относится к геометрии прогнозной области и отсутствию новых артефактов.
    Он не означает 100% точность геологического прогноза. Известные ячейки сохранены.
    Границы мощности оценены из исходных данных; они не заменяют независимо заданные геологические ограничения.</p>
    <p>Время: {report['elapsed_seconds']:.1f} с. Готовые поверхности: папка <code>maps_aligned</code>.
    Исходные известные поверхности: <code>source</code>.</p>
    <h2>Прогнозная область</h2><table><tr><th>Проверка</th><th>До</th><th>После</th></tr>{metric_rows}</table>
    <h2>Статистический порог и консервативная огибающая</h2>
    <p>Глобальный квантиль — диагностический ориентир. В режиме выбранного Stage 1 ограничение не обрезает прогноз ниже уже наблюдённых экстремумов с запасом 1,45. Независимые геологические пределы сохраняются.</p>
    <table><tr><th>Интервал</th><th>Квантильный порог, м</th><th>Принятый максимум, м</th><th>Квантильных флагов до</th><th>После</th></tr>{statistical_rows}</table>
    <p>Процент улучшения не является условием завершения. Мягкий ориентир не используется для перерисовки допустимой мощности.</p>
    <h2>Приёмка</h2><table>{checks}</table>
    <h2>Предупреждения по исходным данным</h2>
    <p>Неизменяемые конфликты не исправляются в прогнозе и не скрываются. Статус с INPUT_WARNINGS сохраняет эту оговорку.</p>
    <table><tr><th>Интервал</th><th>Отрицательная мощность</th><th>Ниже минимума</th><th>Выше максимума</th><th>Тип</th></tr>{warnings}</table>
    <h2>Выходные поверхности</h2><table><tr><th>Горизонт</th><th>Изменено ячеек</th><th>Максимальная поправка</th><th>Известных изменено</th><th>Файл</th></tr>{''.join(rows)}</table>
    <h2>Карты до / после</h2>{''.join(images)}</body></html>'''
