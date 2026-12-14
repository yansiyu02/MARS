"""Source-tree portability checks; no external assets, models, or GPU calls."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import project_paths as paths


class ProjectPathsTests(unittest.TestCase):
    def test_local_runtime_and_encoder_script_layout(self):
        self.assertEqual(paths.RUNTIME_ROOT, ROOT / 'src')
        sys.path.insert(0, str(paths.RUNTIME_ROOT))
        from agentic_model_selection.paths import encoder_dir
        self.assertEqual(paths.ENCODER_DIR, encoder_dir().resolve())
        self.assertTrue((paths.RUNTIME_ROOT / 'agentic_model_selection/data.py').is_file())
        self.assertTrue((paths.RUNTIME_ROOT / 'selection_embed/data/features.py').is_file())
        self.assertTrue((paths.ENCODER_SOURCE / 'scripts/train.py').is_file())
        self.assertEqual(paths.runtime_file('encoder_c553813/src/selection_embed/data/features.py'),
                         paths.RUNTIME_ROOT / 'selection_embed/data/features.py')
        self.assertEqual(paths.runtime_file('encoder_c553813/scripts/train.py'),
                         paths.ENCODER_SOURCE / 'scripts/train.py')

    def test_overrides_do_not_relocate_source_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
                       MARS_PROJECT_ROOT=str(root / 'work'), MARS_DATA_DIR=str(root / 'data'),
                       MARS_MODEL_DIR=str(root / 'models'), MARS_ENCODER_DIR=str(root / 'encoder'),
                       MARS_CHATTS_REPO=str(root / 'ChatTS'), MARS_RESULTS_DIR=str(root / 'results'))
            result = subprocess.run([sys.executable, '-c',
                'import json,project_paths as p; print(json.dumps({k:str(getattr(p,k)) for k in '
                '["PROJECT_ROOT","RUNTIME_ROOT","DATA_DIR","MODEL_DIR","ENCODER_DIR","CHATTS_REPO","RESULTS_DIR"]}))'],
                cwd=root, env=env, check=True, capture_output=True, text=True)
            actual = json.loads(result.stdout)
            self.assertEqual(actual['PROJECT_ROOT'], str(root / 'work'))
            self.assertEqual(actual['RUNTIME_ROOT'], str(ROOT / 'src'))
            for name, subdir in [('DATA_DIR', 'data'), ('MODEL_DIR', 'models'),
                                 ('ENCODER_DIR', 'encoder'), ('CHATTS_REPO', 'ChatTS'),
                                 ('RESULTS_DIR', 'results')]:
                self.assertEqual(actual[name], str(root / subdir))
            self.assertFalse((root / 'work').exists())

    def test_asset_families(self):
        self.assertEqual(paths.asset_path('data/file.jsonl'), paths.DATA_DIR / 'file.jsonl')
        self.assertEqual(paths.asset_path('models/Qwen3.5-9B'), paths.MODEL_DIR / 'Qwen3.5-9B')
        self.assertEqual(paths.asset_path('selection_embedding_data/datasets.jsonl'),
                         paths.ENCODER_DIR / 'data/datasets.jsonl')
        self.assertEqual(paths.asset_path('ChatTS/chatts'), paths.CHATTS_REPO / 'chatts')
        self.assertEqual(paths.asset_path('AgenticSelection/outputs/run/records.jsonl'),
                         paths.RESULTS_DIR / 'run/records.jsonl')

    def test_absent_audit_is_actionable_not_generated(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / 'audit.json'
            with self.assertRaisesRegex(FileNotFoundError, 'Historical audit evidence is not bundled'):
                paths.read_audit(missing)
            self.assertFalse(missing.exists())

    def test_queue_default_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, MARS_PROJECT_ROOT=directory, PYTHONDONTWRITEBYTECODE='1')
            env.pop('MARS_ALLOW_EXECUTION', None)
            result = subprocess.run([sys.executable, str(ROOT / 'rerun/supervise.py')],
                                    cwd=directory, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Execution disabled by default', result.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_wrapper_from_unrelated_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(['bash', str(ROOT / 'env/run.sh'), '-c',
                                     'import agentic_model_selection.data; print("local runtime available")'],
                                    cwd=directory, env=dict(os.environ, MARS_PYTHON=sys.executable),
                                    capture_output=True, text=True, check=True)
            self.assertIn('local runtime available', result.stdout)

    def test_scoring_missing_audit_error_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, MARS_PROJECT_ROOT=directory, PYTHONDONTWRITEBYTECODE='1')
            result = subprocess.run([sys.executable, str(ROOT / 'rerun/score_same_cases.py'),
                                     '--cache', str(Path(directory) / 'cases.jsonl'),
                                     '--output', str(Path(directory) / 'output')],
                                    cwd=directory, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Historical audit evidence is not bundled', result.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
