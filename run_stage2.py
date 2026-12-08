import os,sys,argparse,time,json,struct
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
sys.path.insert(0,str(Path(__file__).parent/'code/src'))
import numpy as np
from geosurface_plugin.surface_alignment import _load_surfaces,_build_pair_models,AlignmentSettings
from geosurface_plugin.reference_preserving_alignment import align_reference_stack
from geosurface_plugin.grid_data import read_grd,write_grd,headers_equal

def export_grid(path,h,z):
 path.parent.mkdir(parents=True,exist_ok=True)
 if max(h.shape)>32767:write_grd(path,h,z)
 else:
  finite=np.isfinite(z)
  with path.open('wb') as handle:
   handle.write(struct.pack('<4shh6d',b'DSBB',h.nx,h.ny,h.xmin,h.xmax,h.ymin,h.ymax,float(z[finite].min()),float(z[finite].max())));handle.write(np.where(finite,z,np.float32(1.70141e38)).astype('<f4').tobytes())
 hh,v=read_grd(path)
 if not headers_equal(hh,h) or not np.array_equal(z,v,equal_nan=True):raise ValueError('Exported GRD values differ: '+str(path))

def main():
 parser=argparse.ArgumentParser(description='Preserve the incoming Stage1 geometry; correct only interval violations.');parser.add_argument('--input',type=Path,default=Path(__file__).parent/'Stage1_reference');parser.add_argument('--output',type=Path);parser.add_argument('--choose-input',action='store_true');parser.add_argument('--reviewed-reference',action='store_true');args=parser.parse_args()
 if args.choose_input:
  import tkinter as tk
  from tkinter import filedialog
  root=tk.Tk();root.withdraw();chosen=filedialog.askdirectory(title='Выберите готовый Stage1: quality_report.json, maps, source');root.destroy()
  if not chosen:return 0
  args.input=Path(chosen)
 out=args.output or Path(__file__).parent/('Run_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True,exist_ok=False);start=time.time()
 s,r=_load_surfaces(args.input.resolve());p=_build_pair_models(s,AlignmentSettings(reference_reviewed=args.reviewed_reference),r)
 final,report=align_reference_stack(s,p,reviewed_reference=args.reviewed_reference,log=lambda t:print(t,flush=True))
 for i,a in enumerate(s):export_grid(out/'Stage2/maps'/(a.surface_id+'.grd'),a.header,final[i])
 intervals=[]
 for i,pair in enumerate(p):
  file=str(i+1).zfill(2)+'_interval.grd';export_grid(out/'Stage2/thickness'/file,s[0].header,final[pair.lower_index]-final[pair.upper_index]);intervals.append(dict(file='Stage2/thickness/'+file,upper=pair.upper_title,lower=pair.lower_title))
 report.update(input_stage1=str(args.input.resolve()),elapsed_seconds=time.time()-start,export_grd_readback_exact=True,thickness_files=intervals)
 (out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(report['stage2_status']);print('Общий контроль: '+report['closure_gate']);print('Результат: '+str(out));return 0 if report['stage2_status']=='ALIGNED_REFERENCE_PRESERVED' else 2

if __name__=='__main__':
 try:sys.exit(main())
 except Exception:
  import traceback;traceback.print_exc();sys.exit(1)
