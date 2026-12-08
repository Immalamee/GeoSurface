"""One installation and launcher for grid completion, profiles and Stage2."""
from pathlib import Path
import argparse,json,os,sys,time,traceback
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code/src'))

def run_project_file(path,log=print,cancel=lambda:False):
    path=Path(path).resolve();doc=json.loads(path.read_text(encoding='utf-8-sig'))
    task=doc.get('task');base=path.parent
    def loc(s):
        p=Path(s);return p if p.is_absolute() else (base/p).resolve()
    if task in ('interprofile','profile_extrapolation'):
        from geosurface_plugin.interprofile import ProfileSettings,run_interprofile
        settings=dict(doc.get('settings',{}))
        if task=='profile_extrapolation':settings['operation']='extrapolation';settings.setdefault('cell_size',250.)
        return run_interprofile(loc(doc['input']),loc(doc['output']),ProfileSettings(**settings),log,cancel)
    if task=='grid_completion':
        from geosurface_plugin.reconstruction_engine import run_project
        # The wrapper points at an existing native project instead of rewriting it.
        return run_project(loc(doc['native_project']),log=log,cancel_flag=cancel)
    if task=='alignment':
        import subprocess
        cmd=[sys.executable,str(ROOT/'run_stage2.py'),'--input',str(loc(doc['input'])),'--output',str(loc(doc['output']))]
        if doc.get('reviewed_reference'):cmd.append('--reviewed-reference')
        subprocess.run(cmd,check=True);return {'task':task}
    raise ValueError('Неизвестная задача проекта: '+str(task))

def main():
    parser=argparse.ArgumentParser(description='GeoSurface: GRD, межпрофильное восстановление и увязка')
    parser.add_argument('--project',type=Path);parser.add_argument('--inspect',type=Path);args=parser.parse_args()
    if args.inspect:
        from geosurface_plugin.profile_data import load_horizons,order_by_prefix
        h=order_by_prefix(load_horizons(args.inspect))
        print(json.dumps([dict(name=s.name,points=len(s.z),profile_ids=s.profile_ids is not None,crs=s.crs) for s in h],ensure_ascii=False,indent=2));return 0
    if args.project:
        run_project_file(args.project);return 0
    from geosurface_plugin.unified_studio import main as studio
    studio(ROOT);return 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception:traceback.print_exc();sys.exit(1)
