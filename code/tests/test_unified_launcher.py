import importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('unified_launcher_under_test',ROOT/'run_geosurface.py');launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)

class UnifiedLauncherTests(unittest.TestCase):
    def test_external_task_is_not_silently_interpolation(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'project.json';p.write_text(json.dumps({'task':'profile_extrapolation','input':'data.zip','output':'forecast'}))
            with patch('geosurface_plugin.interprofile.run_interprofile',return_value={'ok':True}) as run:
                launcher.run_project_file(p);cfg=run.call_args.args[2];self.assertEqual(cfg.operation,'extrapolation');self.assertEqual(cfg.cell_size,250.)
    def test_grid_completion_delegates_to_existing_native_project(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'project.json';p.write_text(json.dumps({'task':'grid_completion','native_project':'native.json'}))
            with patch('geosurface_plugin.reconstruction_engine.run_project',return_value={'ok':True}) as run:
                self.assertEqual(launcher.run_project_file(p),{'ok':True})
                self.assertEqual(run.call_args.args[0],Path(td)/'native.json')
                self.assertIn('log',run.call_args.kwargs);self.assertIn('cancel_flag',run.call_args.kwargs)
    def test_profile_task_passes_settings_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'project.json';p.write_text(json.dumps({'task':'interprofile','input':'data.zip','output':'new','settings':{'cell_size':150}}))
            with patch('geosurface_plugin.interprofile.run_interprofile',return_value={'ok':True}) as run:
                self.assertEqual(launcher.run_project_file(p),{'ok':True})
                self.assertEqual(run.call_args.args[:2],(Path(td)/'data.zip',Path(td)/'new'));self.assertEqual(run.call_args.args[2].cell_size,150)
    def test_alignment_uses_v22_and_does_not_assume_reviewed_reference(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'project.json';p.write_text(json.dumps({'task':'alignment','input':'old','output':'new'}))
            with patch('subprocess.run') as run:
                launcher.run_project_file(p);args=run.call_args.args[0]
                self.assertIn(str(ROOT/'run_stage2.py'),args);self.assertNotIn('--reviewed-reference',args)
    def test_unknown_task_is_error(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'project.json';p.write_text('{"task":"anything"}')
            with self.assertRaises(ValueError):launcher.run_project_file(p)
