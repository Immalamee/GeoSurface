"""Recalculate from measured sources in a previous result, without legacy stages."""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

from .coherent_pipeline import run_joint_project, resolve
from .surface_alignment import run_alignment


def run_pipeline(project: Path,both: bool=True,progress=None,log=None) -> dict:
    start=time.perf_counter()
    def advance(done,total,message):
        if progress:progress((70 if both else 100)*done/total,100,message)
    report=run_joint_project(project,progress=advance,log=log)
    if both:
        folder=Path(report['output_dir'])
        report=run_alignment(folder,folder/'Stage2',
            progress=lambda done,total,msg:progress(70+30*done/total,100,msg) if progress else None,
            log=log)
    report['pipeline_elapsed_seconds']=time.perf_counter()-start
    return report


def build_project(stage1: Path, transforms: Path, output: Path) -> Path:
    report=json.loads((stage1/'quality_report.json').read_text(encoding='utf-8-sig'))
    files=[]
    for i,row in enumerate(report['surfaces']):
        source=resolve(row['source'],stage1)
        if not source.is_file():
            raise FileNotFoundError(f"Не найдена исходная известная поверхность: {row['source']}")
        files.append({'path':str(source),'name':row['title'],'role':'surface','order':i,'enabled':True})
    paths=sorted({*transforms.rglob('*.grd'),*transforms.rglob('*.GRD')})
    if not paths:raise FileNotFoundError('В папке трансформант нет GRD')
    files.extend({'path':str(p.resolve()),'name':p.stem,'role':'auxiliary','enabled':True} for p in paths)
    output.mkdir(parents=True,exist_ok=True)
    project={'files':files,'target_header':report['target_grid'],
             'output_dir':str(output.resolve()),'compare_stage1_dir':str(stage1.resolve()),
             'cache_dir':str((transforms/'.geosurface_joint_cache').resolve()),'settings':{}}
    path=output/'surface_completion_project.json'
    path.write_text(json.dumps(project,ensure_ascii=False,indent=2),encoding='utf-8')
    return path


def gui() -> None:
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    import webbrowser
    root=tk.Tk();root.title('GeoSurface v19 — прогноз и увязка');root.geometry('850x460');root.configure(bg='white')
    style=ttk.Style(root)
    style.configure('TFrame',background='white');style.configure('TLabel',background='white')
    fields=[tk.StringVar() for _ in range(3)]
    both=tk.BooleanVar(value=True)
    status=tk.StringVar(value='Выберите папки. Старый многочасовой расчёт не используется.')
    panel=ttk.Frame(root,padding=22);panel.pack(fill='both',expand=True);panel.columnconfigure(1,weight=1)
    ttk.Label(panel,text='Совместный пересчёт горизонтов',font=('Segoe UI',18,'bold')).grid(row=0,column=0,columnspan=3,sticky='w',pady=(0,15))
    for i,label in enumerate(('Готовый результат Stage 1','Папка трансформант GRD','Папка для нового результата')):
        ttk.Label(panel,text=label).grid(row=i+1,column=0,sticky='w',pady=8)
        ttk.Entry(panel,textvariable=fields[i]).grid(row=i+1,column=1,sticky='ew',padx=10)
        def choose(index=i,prompt=label):
            path=filedialog.askdirectory(title=prompt)
            if path:fields[index].set(path)
        ttk.Button(panel,text='Выбрать…',command=choose).grid(row=i+1,column=2)
    ttk.Checkbutton(panel,text='После прогноза выполнить Stage 2',variable=both).grid(row=5,column=0,columnspan=3,sticky='w')
    progress=ttk.Progressbar(panel,maximum=100);progress.grid(row=6,column=0,columnspan=3,sticky='ew',pady=16)
    ttk.Label(panel,textvariable=status,wraplength=790).grid(row=7,column=0,columnspan=3,sticky='w')
    events=queue.Queue();report_holder=[]
    def start():
        stage1,transforms,destination=[Path(v.get()).expanduser().resolve() for v in fields]
        if not(stage1/'quality_report.json').is_file() or not transforms.is_dir():
            messagebox.showerror('Папки','Выберите результат Stage 1 с quality_report.json и папку трансформант.');return
        if not fields[2].get():messagebox.showerror('Результат','Выберите папку для нового результата.');return
        button.configure(state='disabled')
        run_both=both.get()
        output=destination/f'Joint_{time.strftime("%Y%m%d_%H%M%S")}'
        def work():
            try:
                project=build_project(stage1,transforms,output)
                report=run_pipeline(project,both=run_both,
                    progress=lambda done,total,msg:events.put(('progress',(100*done/total,msg))),
                    log=lambda msg:events.put(('log',msg)))
                events.put(('done',report))
            except Exception as exc:events.put(('error',str(exc)))
        threading.Thread(target=work,daemon=True).start()
    button=ttk.Button(panel,text='Рассчитать',command=start);button.grid(row=4,column=0,columnspan=2,sticky='w',pady=12)
    open_button=ttk.Button(panel,text='Открыть результат',state='disabled',command=lambda:webbrowser.open(Path(report_holder[0]['report_html']).as_uri()))
    open_button.grid(row=4,column=2)
    def poll():
        try:
            while True:
                kind,value=events.get_nowait()
                if kind=='progress':progress.configure(value=value[0]);status.set(value[1])
                elif kind=='log':status.set(value)
                elif kind=='done':
                    report_holder[:]=[value];button.configure(state='normal');open_button.configure(state='normal')
                    if 'alignment' in value:
                        from .alignment_report import status_text
                        status.set(status_text(value['alignment'])+f" · {value['pipeline_elapsed_seconds']:.0f} с")
                    else:
                        status.set(f"Stage 1: {value['spatial_acceptance']['reason']} · {value['elapsed_seconds']:.0f} с")
                elif kind=='error':button.configure(state='normal');status.set(value);messagebox.showerror('Расчёт',value)
        except queue.Empty:pass
        root.after(150,poll)
    poll();root.mainloop()


def main() -> int:
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage1');parser.add_argument('--transforms');parser.add_argument('--output')
    parser.add_argument('--stage1-only',action='store_true')
    args=parser.parse_args()
    if not any((args.stage1,args.transforms,args.output)):gui();return 0
    if not all((args.stage1,args.transforms,args.output)):parser.error('Нужны --stage1, --transforms и --output')
    path=build_project(Path(args.stage1).resolve(),Path(args.transforms).resolve(),Path(args.output).resolve())
    run_pipeline(path,both=not args.stage1_only);return 0


if __name__=='__main__':raise SystemExit(main())
