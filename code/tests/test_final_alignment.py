import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from geosurface_plugin.grid_data import GridHeader,write_grd,read_grd
from geosurface_plugin.surface_alignment import (
    AlignmentSettings,AlignmentSurface,PairModel,_align_arrays,run_alignment,_load_surfaces)
from geosurface_plugin.local_stack_alignment import project
from geosurface_plugin.alignment_report import status_text


def stack(n=4,shape=(64,80),cell=(100,100),unit=1.,offset=0.,footprint='west'):
    y,x=np.indices(shape);h=GridHeader(shape[1],shape[0],0,(shape[1]-1)*cell[0],0,(shape[0]-1)*cell[1])
    known=(x<18) if footprint=='west' else ((x-shape[1]/2)**2+(y-shape[0]/2)**2<14**2)
    rows=[]
    for i in range(n):
        z=(offset+unit*(100+.06*x+.04*y+i*(20+.015*x+.01*y))).astype('f')
        source=np.where(known,z,np.nan).astype('f')
        rows.append(AlignmentSurface(f'arbitrary_{i}',f'Horizon {i+17}',h,Path('unused'),None,None,
            z,None,source,known.copy(),np.full(shape,.6,np.float32),40*unit,float(np.median(z))))
    pairs=[PairModel(i,i+1,rows[i].surface_id,rows[i+1].surface_id,rows[i].title,rows[i+1].title,
        True,'test_measured',1.,int(known.sum()),unit,10*unit,20*unit,28*unit,35*unit,0) for i in range(n-1)]
    return rows,pairs


def solve(rows,pairs,**kwargs):
    return _align_arrays(rows,pairs,AlignmentSettings(**kwargs),progress=lambda *a:None,log=lambda *a:None)[:2]


class FinalAlignmentTests(unittest.TestCase):
    def assert_ready(self,out,diag,rows,pairs):
        self.assertTrue(diag['closure_gate']['passed'],diag['closure_gate'])
        self.assertTrue(all(diag['closure_gate']['checks'].values()))
        for a,s in zip(out,rows):
            np.testing.assert_array_equal(a[s.known_mask],s.known_values[s.known_mask])
        for p in pairs:
            mask=~(rows[p.upper_index].known_mask&rows[p.lower_index].known_mask)
            g=out[p.lower_index].astype('d')-out[p.upper_index]
            self.assertGreaterEqual(float(g[mask].min()),p.floor-2e-5)
            self.assertLessEqual(float(g[mask].max()),p.ceiling+2e-5)

    def test_valid_stack_is_successful_exact_noop(self):
        rows,pairs=stack();out,diag=solve(rows,pairs)
        self.assert_ready(out,diag,rows,pairs)
        self.assertEqual(diag['closure_gate']['status'],'READY_FOR_STAGE_3')
        self.assertTrue(diag['no_alignment_required']);self.assertFalse(diag['applied'])
        self.assertIn('изменения не требуются',status_text(diag))
        for a,s in zip(out,rows):np.testing.assert_array_equal(a,s.values)

    def test_different_layer_counts_grids_footprints_and_spacing(self):
        for n,shape,cell,foot in [(2,(64,80),(100,100),'west'),(4,(73,91),(500,1000),'island'),
                                  (7,(80,96),(1000,500),'west'),(11,(48,82),(200,200),'island')]:
            with self.subTest(layers=n,shape=shape,cell=cell):
                rows,pairs=stack(n,shape,cell,footprint=foot)
                rows[n//2].values[4:7,-12:-9]+=18
                out,diag=solve(rows,pairs)
                self.assert_ready(out,diag,rows,pairs)
                self.assertTrue(diag['applied'])
                for a,s in zip(out,rows):
                    np.testing.assert_array_equal(a[25:30,5:10],s.values[25:30,5:10])

    def test_local_crossing_repaired_without_changing_remote_forecast(self):
        rows,pairs=stack(3);rows[1].values[40:43,52:55]=rows[0].values[40:43,52:55]-2
        out,diag=solve(rows,pairs)
        self.assert_ready(out,diag,rows,pairs);self.assertEqual(diag['before']['crossings'],9)
        for a,s in zip(out,rows):np.testing.assert_array_equal(a[20:30,70:80],s.values[20:30,70:80])

    def test_partially_fixed_horizons_are_preserved(self):
        rows,pairs=stack(5)
        rows[-1].known_mask[30:45,48:60]=True
        rows[-1].known_values[30:45,48:60]=rows[-1].values[30:45,48:60]
        rows[2].values[36:38,52:54]+=19
        out,diag=solve(rows,pairs);self.assert_ready(out,diag,rows,pairs)

    def test_known_conflicts_are_warned_and_never_modified(self):
        rows,pairs=stack(3)
        rows[1].values[8:10,8:10]=rows[0].values[8:10,8:10]-3
        rows[1].known_values[8:10,8:10]=rows[1].values[8:10,8:10]
        out,diag=solve(rows,pairs);self.assert_ready(out,diag,rows,pairs)
        self.assertEqual(diag['closure_gate']['status'],'READY_FOR_STAGE_3_WITH_INPUT_WARNINGS')
        self.assertEqual(diag['input_warnings'][0]['negative_thickness'],4)

    def test_impossible_non_adjacent_fixed_span_blocks(self):
        rows,pairs=stack(3)
        rows[0].known_mask[40:42,50:52]=True;rows[2].known_mask[40:42,50:52]=True
        rows[2].values[40:42,50:52]=rows[0].values[40:42,50:52]+.5
        for s in (rows[0],rows[2]):s.known_values[s.known_mask]=s.values[s.known_mask]
        out,diag=solve(rows,pairs)
        self.assertFalse(diag['closure_gate']['passed']);self.assertEqual(diag['closure_gate']['status'],'BLOCKED_STAGE_2')
        self.assertIn('infeasible_fixed_anchor_spans:4',diag['safety_reasons'])
        for a,s in zip(out,rows):np.testing.assert_array_equal(a,s.values)

    def test_feasible_fixed_span_exactly_at_floor_is_supported(self):
        rows,pairs=stack(3)
        region=(slice(40,42),slice(50,52))
        rows[0].known_mask[region]=True;rows[2].known_mask[region]=True
        rows[2].values[region]=rows[0].values[region]+2
        rows[1].values[region]=rows[0].values[region]-.5
        for s in (rows[0],rows[2]):s.known_values[s.known_mask]=s.values[s.known_mask]
        out,diag=solve(rows,pairs);self.assert_ready(out,diag,rows,pairs)

    def test_units_and_elevation_offset_do_not_change_acceptance(self):
        results=[]
        for unit,offset in [(1.,0.),(.01,0.),(100.,0.),(1.,10000.)]:
            rows,pairs=stack(3,unit=unit,offset=offset)
            rows[1].values[40:42,52:54]+=18*unit
            out,diag=solve(rows,pairs);self.assert_ready(out,diag,rows,pairs)
            results.append([(a-offset)/unit for a in out])
        for out in results[1:]:
            for a,b in zip(results[0],out):np.testing.assert_allclose(a,b,atol=.03,rtol=0)

    def test_missing_sources_and_unresolved_constraints_cannot_pass(self):
        rows,pairs=stack();rows[0].known_values=None
        _,diag=solve(rows,pairs);self.assertFalse(diag['closure_gate']['passed'])
        rows,pairs=stack();pairs[1].active=False
        _,diag=solve(rows,pairs);self.assertFalse(diag['closure_gate']['passed'])
        self.assertFalse(diag['closure_gate']['checks']['input_constraints_resolved'])

    def test_stage1_anchor_changes_and_nonfinite_forecast_block(self):
        rows,pairs=stack();rows[0].values[4,5]+=1
        _,diag=solve(rows,pairs);self.assertFalse(diag['closure_gate']['passed'])
        rows,pairs=stack();rows[0].values[50,60]=np.nan
        _,diag=solve(rows,pairs);self.assertFalse(diag['closure_gate']['passed'])
        self.assertFalse(diag['closure_gate']['checks']['finite_output'])

    def test_existing_fan_does_not_get_successful_noop(self):
        rows,pairs=stack(2,shape=(256,256));y,x=np.indices(rows[0].values.shape)
        fan=7*np.sin(65*np.arctan2(y-128,x-10))*np.clip((x-18)/150,0,1)
        rows[1].values+=fan.astype('f')
        rows[1].known_values[rows[1].known_mask]=rows[1].values[rows[1].known_mask]
        _,diag=solve(rows,pairs)
        self.assertFalse(diag['closure_gate']['passed'])
        self.assertFalse(diag['closure_gate']['checks']['existing_ray_guard_passed'])

    def test_weighted_projection_matches_independent_qp(self):
        rng=np.random.default_rng(2051)
        for n in (2,4,7):
            rows,pairs=stack(n)
            v=rng.normal(0,12,n);w=rng.uniform(.4,2,n);mob=(1/w)[:,None,None]
            bounds=[(1.,35.)]*(n-1)
            z,_=project(v[:,None,None],mob,pairs,bounds,1000)
            cons=[{'type':'ineq','fun':lambda a,i=i:a[i+1]-a[i]-1} for i in range(n-1)]
            cons += [{'type':'ineq','fun':lambda a,i=i:35-a[i+1]+a[i]} for i in range(n-1)]
            ref=minimize(lambda a:float(np.sum(w*(a-v)**2)),np.arange(n)*3.,constraints=cons,
                method='SLSQP',options={'ftol':1e-9,'maxiter':1000})
            self.assertTrue(ref.success,ref.message)
            np.testing.assert_allclose(z[:,0,0],ref.x,atol=2e-5)

    def test_exported_and_moved_folder_remains_valid_input(self):
        rows,pairs=stack(3,shape=(32,48))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);stage1=root/'input';stage1.mkdir();entries=[]
            for i,s in enumerate(rows):
                write_grd(stage1/f'{i}.grd',s.header,s.values)
                write_grd(stage1/f'{i}_source.grd',s.header,s.known_values)
                entries.append(dict(surface_id=s.surface_id,title=s.title,completed_map=f'{i}.grd',source=f'{i}_source.grd'))
            rel=[dict(active=True,upper=p.upper_title,lower=p.lower_title,gap_floor=p.floor,gap_ceiling=p.ceiling,
                      median_gap=p.median,positive_fraction=1.) for p in pairs]
            (stage1/'quality_report.json').write_text(json.dumps(dict(surfaces=entries,
                target_grid=rows[0].header.to_dict(),stratigraphy={'relations':rel},
                spatial_acceptance={'ready_for_stage_2':True})))
            r=run_alignment(stage1,root/'out',progress=lambda *a:None,log=lambda *a:None)
            self.assertTrue(r['alignment']['closure_gate']['passed'],r['alignment']['closure_gate'])
            self.assertTrue(r['export_readback']['passed'])
            moved=root/'moved';shutil.move(r['output_dir'],moved);shutil.rmtree(stage1)
            loaded,_=_load_surfaces(moved)
            for s,original in zip(loaded,rows):
                np.testing.assert_array_equal(s.known_mask,original.known_mask)
                np.testing.assert_array_equal(s.values,original.values)
            rerun=run_alignment(moved,root/'rerun',progress=lambda *a:None,log=lambda *a:None)
            self.assertTrue(rerun['alignment']['no_alignment_required'])
            self.assertTrue(rerun['alignment']['closure_gate']['passed'])


if __name__=='__main__':unittest.main()
