"""Unified Tk launcher; legacy Stage1/Stage2 continue to use their own engines."""
from pathlib import Path
import json,queue,subprocess,sys,threading,time,webbrowser
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from .profile_data import load_horizons,order_by_prefix
from .interprofile import ProfileSettings,run_interprofile

class GeoSurfaceStudio(tk.Tk):
    def __init__(self,root):
        super().__init__();self.root=Path(root);self.title('GeoSurface — единая система');self.geometry('1120x850');self.minsize(1000,730)
        self.events=queue.Queue();self.cancel=threading.Event();self.worker=None;self.horizons=[];self.input=tk.StringVar();self.output=tk.StringVar();self.step=tk.StringVar(value='100');self.support=tk.StringVar(value='5000');self.block=tk.StringVar(value='6000');self.buffer=tk.StringVar(value='200');self.method=tk.StringVar(value='auto');self.order=tk.StringVar();self.confirmed=tk.BooleanVar();self.alignment=tk.BooleanVar();self.metric=tk.BooleanVar();self.status=tk.StringVar(value='Выберите задачу. Для новых горизонтов откройте вкладку «Между профилями».')
        self.operation=tk.StringVar(value='Экстраполяция');self.target=tk.StringVar();self.step.set('250');self.status.set('Профильные данные: по умолчанию выбрана внешняя экстраполяция.');self.title('GeoSurface — экстраполяция и восстановление')
        ttk.Label(self,text='GeoSurface: восстановление и увязка',font=('Segoe UI',20,'bold')).pack(anchor='w',padx=18,pady=12)
        tabs=ttk.Notebook(self);tabs.pack(fill='both',expand=True,padx=18)
        profiles=ttk.Frame(tabs,padding=12);grids=ttk.Frame(tabs,padding=15);stage2=ttk.Frame(tabs,padding=15)
        tabs.add(profiles,text='Профильные данные (SHP / CSV)');tabs.add(grids,text='GRD с пропусками — этап 1');tabs.add(stage2,text='Готовые GRD — этап 2')
        modebar=ttk.Frame(profiles);modebar.pack(fill='x');ttk.Label(modebar,text='Задача:').pack(side='left')
        mode=ttk.Combobox(modebar,textvariable=self.operation,values=['Экстраполяция','Интерполяция'],state='readonly',width=24);mode.pack(side='left',padx=10);mode.bind('<<ComboboxSelected>>',self.mode_changed)
        self.profile_help=ttk.Label(profiles,text='Внешний прогноз за пределы покрытия. Проверка скрывает внешние участки. Трансформанты не обязательны.',wraplength=1000);self.profile_help.pack(anchor='w',pady=4)
        form=ttk.Frame(profiles);form.pack(fill='x',pady=8);form.columnconfigure(1,weight=1)
        def row(n,title,var,command=None):
            ttk.Label(form,text=title).grid(row=n,column=0,sticky='w',pady=3,padx=(0,10));ttk.Entry(form,textvariable=var).grid(row=n,column=1,sticky='ew')
            if command:ttk.Button(form,text='Выбрать',command=command).grid(row=n,column=2,padx=8)
        row(0,'ZIP с точечными горизонтами',self.input,self.choose_input);row(1,'Новая папка результата',self.output,self.choose_output)
        row(2,'Шаг сетки, м',self.step);row(3,'Дальность от данных / поддержка, м',self.support);row(4,'Размер блока (только интерполяция), м',self.block);row(5,'Защитная полоса проверки, м',self.buffer)
        row(6,'Порядок снизу вверх (имена через запятую)',self.order)
        ttk.Label(form,text='Метод интерполяции').grid(row=7,column=0,sticky='w');self.method_widget=ttk.Combobox(form,textvariable=self.method,values=['auto','linear','cubic'],state='disabled');self.method_widget.grid(row=7,column=1,sticky='w')
        row(8,'Границы экстраполяции xmin,xmax,ymin,ymax',self.target)
        ttk.Checkbutton(profiles,text='XY точно в метрах (только если у файлов нет метаданных проекции)',variable=self.metric).pack(anchor='w')
        ttk.Checkbutton(profiles,text='Выполнить этап 2 после построения (по умолчанию только запрет пересечений)',variable=self.alignment).pack(anchor='w')
        ttk.Checkbutton(profiles,text='Порядок горизонтов снизу вверх проверен мной',variable=self.confirmed).pack(anchor='w')
        ttk.Label(profiles,text='Экстраполяция: скрываются внешние части покрытия в четырёх направлениях. На картах зоны прогноза выделяются отдельно.\nИсходные точки сохраняются отдельно. Ошибка переноса на сетку и внешняя проверочная ошибка — разные показатели.',wraplength=1000).pack(anchor='w',pady=7)
        actions=ttk.Frame(profiles);actions.pack(fill='x');ttk.Button(actions,text='Проверить вход',command=self.inspect).pack(side='left');self.run_button=ttk.Button(actions,text='Построить поверхности',command=self.run);self.run_button.pack(side='left',padx=8);ttk.Button(actions,text='Остановить',command=self.cancel.set).pack(side='left');ttk.Button(actions,text='Открыть результат',command=self.open_result).pack(side='right')
        self.log=tk.Text(profiles,height=12,wrap='word');self.log.pack(fill='both',expand=True,pady=8)
        ttk.Label(grids,text='Существующий режим Stage1: исходные структурные GRD и трансформанты.\nАлгоритмы и формат проекта сохранены.',font=('Segoe UI',12)).pack(anchor='w',pady=15)
        ttk.Button(grids,text='Открыть восстановление GRD',command=lambda:self.launch(['-m','geosurface_plugin.studio'])).pack(anchor='w')
        ttk.Label(stage2,text='Существующая увязка v22 готового Stage1: минимальные вертикальные поправки и пространственный контроль.\nВыберите папку с quality_report.json, maps и исходными GRD.',font=('Segoe UI',12)).pack(anchor='w',pady=15)
        ttk.Button(stage2,text='Открыть выбор Stage1 для увязки v22',command=lambda:self.launch([str(self.root/'run_stage2.py'),'--choose-input'])).pack(anchor='w')
        ttk.Label(self,textvariable=self.status,wraplength=1060).pack(fill='x',padx=18,pady=10)
        self.after(150,self.poll);self.protocol('WM_DELETE_WINDOW',self.close)

    def launch(self,args):
        import os
        env=os.environ.copy();env['PYTHONPATH']=str(self.root/'code/src')+os.pathsep+env.get('PYTHONPATH','')
        subprocess.Popen([sys.executable,*args],cwd=self.root,env=env)
    def choose_input(self):
        p=filedialog.askopenfilename(filetypes=[('Горизонты','*.zip *.csv'),('Все файлы','*.*')])
        if p:self.input.set(p);self.output.set(str(Path(p).parent/('GeoSurface_Run_'+time.strftime('%Y%m%d_%H%M%S'))));self.horizons=[];self.order.set('');self.confirmed.set(False)
    def choose_output(self):
        p=filedialog.askdirectory(title='Родительская папка результата')
        if p:self.output.set(str(Path(p)/('GeoSurface_Run_'+time.strftime('%Y%m%d_%H%M%S'))))
    def background(self,fn):
        if self.worker and self.worker.is_alive():messagebox.showinfo('Расчёт','Дождитесь завершения текущей операции');return
        self.cancel.clear();self.run_button.configure(state='disabled')
        def work():
            try:fn()
            except Exception as e:
                import traceback
                self.events.put(('log',traceback.format_exc()));self.events.put(('error',str(e)))
            finally:self.events.put(('idle',None))
        self.worker=threading.Thread(target=work,daemon=True);self.worker.start()
    def inspect(self):
        path=self.input.get();assume=self.metric.get()
        def work():
            hh=order_by_prefix(load_horizons(path,assume_metric=assume));self.events.put(('input',(hh,path)))
        self.background(work)
    def run(self):
        try:
            order=[a.strip() for a in self.order.get().split(',') if a.strip()] or None
            cfg=ProfileSettings(cell_size=float(self.step.get()),support_distance=float(self.support.get()),validation_block=float(self.block.get()),validation_buffer=float(self.buffer.get()),method=self.method.get(),assume_metric=self.metric.get(),order=order,order_confirmed=self.confirmed.get(),run_alignment=self.alignment.get())
            cfg.operation='extrapolation' if self.operation.get()=='Экстраполяция' else 'interpolation';cfg.extrapolation_distance=float(self.support.get())
            if cfg.operation=='extrapolation' and not cfg.order_confirmed and (not self.horizons or len(self.horizons)>1):raise ValueError('Проверьте вход и подтвердите порядок горизонтов для совместного продолжения пачки')
            if self.target.get().strip():
                if cfg.operation!='extrapolation':raise ValueError('Явные границы используются только для экстраполяции. Очистите поле для интерполяции.')
                cfg.target_bounds=[float(v.strip()) for v in self.target.get().split(',')]
                if len(cfg.target_bounds)!=4:raise ValueError('Четыре границы: xmin,xmax,ymin,ymax')
            if cfg.run_alignment and not cfg.order_confirmed:raise ValueError('Подтвердите порядок горизонтов перед Stage2')
            src,out=self.input.get(),self.output.get()
            if not src or not out:raise ValueError('Выберите вход и новую папку результата')
        except Exception as e:messagebox.showerror('Параметры',str(e));return
        def work():
            run_interprofile(src,out,cfg,lambda s:self.events.put(('log',s)),self.cancel.is_set);self.events.put(('done',out))
        self.background(work)
    def mode_changed(self,_event=None):
        external=self.operation.get()=='Экстраполяция';self.step.set('250' if external else '100');self.method_widget.configure(state='disabled' if external else 'readonly')
        self.profile_help.configure(text='Внешнее пространственно связанное продолжение. Проверка — на скрытых краях покрытия.' if external else 'Восстановление внутри оболочки данных. Внешние узлы не заполняются, проверка — на блоках/профилях.')
    def poll(self):
        try:
            while True:
                kind,data=self.events.get_nowait()
                if kind=='log':self.log.insert('end',data+'\n');self.log.see('end');self.status.set(data)
                elif kind=='input':
                    hh,path=data
                    if self.input.get()!=path:continue
                    self.horizons=hh;self.order.set(', '.join(s.name for s in hh));self.confirmed.set(False)
                    self.log.insert('end','\n'.join(f'{s.name}: {len(s.z):,} точек; PROFILE_ID: {s.profile_ids is not None}' for s in hh)+'\n');self.status.set('Вход прочитан. Проверьте порядок снизу вверх. Для совместной экстраполяции и этапа 2 подтвердите его галочкой.')
                elif kind=='idle':self.run_button.configure(state='normal')
                elif kind=='error':self.status.set('Ошибка: '+data);messagebox.showerror('GeoSurface',data)
                elif kind=='done':self.status.set('Построение завершено. Нужна геологическая проверка карт.');messagebox.showinfo('GeoSurface','Результат: '+data+'\nОткройте index.html и quality_report.json.')
        except queue.Empty:pass
        self.after(150,self.poll)
    def open_result(self):
        p=Path(self.output.get())/'index.html'
        if p.is_file():webbrowser.open(p.resolve().as_uri())
        else:messagebox.showinfo('Результат','index.html ещё не создан')
    def close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno('Расчёт','Остановить расчёт и закрыть окно?'):return
            self.cancel.set();self.status.set('Остановка после текущей операции…');self.after(250,self.close_when_idle)
        else:self.destroy()
    def close_when_idle(self):
        if self.worker and self.worker.is_alive():self.after(250,self.close_when_idle)
        else:self.destroy()

def main(root):GeoSurfaceStudio(root).mainloop()
