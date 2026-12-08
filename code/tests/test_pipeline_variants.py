import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from geosurface_plugin.grid_data import GridHeader,write_grd
from geosurface_plugin.rebuild import run_pipeline
from geosurface_plugin.coherent_stack import JointSettings,validate_and_predict
from geosurface_plugin.surface_alignment import _align_arrays,AlignmentSettings
from test_final_alignment import stack


class PipelineVariantTests(unittest.TestCase):
    def test_full_pipeline_on_two_new_datasets(self):
        for n,cell in [(2,500),(5,1000)]:
            with self.subTest(n=n),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);shape=(48,60);y,x=np.indices(shape)
                h=GridHeader(shape[1],shape[0],0,(shape[1]-1)*cell,0,(shape[0]-1)*cell)
                known=(x>12)&(x<45)&(y>8)&(y<39)
                fields=[np.sin(x/16),np.cos(y/20),x/60+y/48]
                files=[]
                for i in range(n):
                    z=(80+.15*x+.05*y+i*(25+.03*x+.02*y)).astype('f')
                    p=root/f'original_surface_{i}.grd';write_grd(p,h,np.where(known,z,np.nan))
                    files.append(dict(path=str(p),role='surface',order=i,name=f'New horizon {i}'))
                for i,f in enumerate(fields):
                    p=root/f'new_transform_{i}.grd';write_grd(p,h,f)
                    files.append(dict(path=str(p),role='auxiliary'))
                project=root/'project.json';project.write_text(json.dumps(dict(files=files,target_header=h.to_dict(),
                    output_dir=str(root/'result'),cache_dir=str(root/'cache'),settings={
                        'joint_stack_max_dim':60,'joint_stack_trees':6,'joint_stack_training_rows':900,'joint_stack_jobs':1})))
                report=run_pipeline(project,progress=lambda *a:None,log=lambda *a:None)
                self.assertEqual(len(report['surfaces']),n)
                self.assertTrue(report['alignment']['closure_gate']['passed'],report['alignment']['closure_gate'])
                self.assertTrue(report['export_readback']['passed'])
                self.assertTrue(report['invariants']['known_cells_preserved'])
                # Reuse the model cache without replacing measured validation.
                repeated=run_pipeline(project,both=False,progress=lambda *a:None,log=lambda *a:None)
                self.assertTrue(repeated['cache']['validated_model_hit'])
                self.assertTrue(repeated['joint_stack_model']['metrics_are_measured'])

    def test_thirty_new_stacks_with_random_layer_and_grid_geometry(self):
        rng=np.random.default_rng(38107)
        for seed in range(30):
            n=int(rng.integers(2,13));shape=(int(rng.integers(40,95)),int(rng.integers(70,125)))
            cells=(int(rng.choice([100,500,1000])),int(rng.choice([100,500,1000])))
            rows,pairs=stack(n,shape,cells,footprint='west' if seed%2 else 'island')
            i=int(rng.integers(1,n));y=3;x=shape[1]-10
            rows[i].values[y:y+2,x:x+2]+=18
            out,diag,_=_align_arrays(rows,pairs,AlignmentSettings(),progress=lambda *a:None,log=lambda *a:None)
            self.assertTrue(diag['closure_gate']['passed'],f'seed={seed},n={n},shape={shape},cells={cells}: {diag["closure_gate"]}')
            self.assertEqual(diag['after']['crossings'],0)
            self.assertEqual(diag['after']['extreme_thickness'],0)
            for a,s in zip(out,rows):np.testing.assert_array_equal(a[s.known_mask],s.known_values[s.known_mask])

    def test_insufficient_common_known_area_has_clear_error(self):
        a=np.full((32,40),np.nan,np.float32);a[:2,:5]=1
        with self.assertRaisesRegex(ValueError,'64'):
            validate_and_predict([a,a+10],np.ones((3,32,40),np.float32),JointSettings(trees=2),log=lambda *a:None)


if __name__=='__main__':unittest.main()
