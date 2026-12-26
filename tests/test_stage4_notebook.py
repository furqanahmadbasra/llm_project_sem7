import json
import unittest

from scripts.sync_stage4_notebook import FILES, NOTEBOOK, ROOT, snapshot


class NotebookTests(unittest.TestCase):
    def test_standalone_snapshot(self):
        nb = json.loads(NOTEBOOK.read_text())
        cells = {c['id']: c for c in nb['cells'] if c['cell_type'] == 'code'}
        for name, cell in cells.items():
            compile(''.join(cell['source']), name, 'exec')
            self.assertFalse(cell['outputs'])
        self.assertEqual(cells['snapshot']['source'], snapshot(),
                         'Run python scripts/sync_stage4_notebook.py')
        bundled = {}
        exec(''.join(snapshot()), dict(install_file=bundled.__setitem__, workspace='test'))
        self.assertEqual(set(bundled), set(FILES))
        for name, text in bundled.items():
            self.assertEqual(text.encode(), (ROOT / name).read_bytes())
        self.assertIn('MODE = "smoke"', ''.join(cells['settings']['source']))
        self.assertIn('GRADE = False', ''.join(cells['judge']['source']))
        self.assertIn('PUBLISH = False', ''.join(cells['publish']['source']))

    def test_disconnect_resume(self):
        import os
        import subprocess
        import sys
        import tempfile
        from datetime import datetime, timezone
        from pathlib import Path
        from unittest.mock import Mock

        cells = {c['id']: ''.join(c['source']) for c in json.loads(NOTEBOOK.read_text())['cells']}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'benchmark_run01'
            run.mkdir()
            path = run / 'judge_base.json'
            items = [{'id': 'one'}, {'id': 'two'}]
            data = dict(model_path='base', settings=dict(model_path='base', prompts=items,
                        max_new_tokens=256), results=[dict(id='one', judge=None)])
            worker = Mock(returncode=0)
            worker.poll.return_value = 0
            launcher = Mock(TimeoutExpired=subprocess.TimeoutExpired)
            launcher.Popen.return_value = worker
            env = dict(run=run, ACTION='generate', RESUME_ONLY=True, prompts='prompts.jsonl',
                       workspace=run, models={'base': 'base'}, MAX_NEW_TOKENS=256, items=items,
                       ids=['one', 'two'], load=lambda p: json.loads(p.read_text()),
                       datetime=datetime, timezone=timezone, os=os, sys=sys, subprocess=launcher,
                       MODE='benchmark', RUN_LABEL='run01', print=Mock())
            with self.assertRaises(FileNotFoundError):
                exec(cells['generate'], env)
            original = json.dumps(data)
            path.write_text(original)

            def finish(timeout):
                copies = list((run / 'checkpoints').glob('*.json'))
                self.assertEqual([p.read_text() for p in copies], [original])
                data['results'].append(dict(id='two', judge=None))
                path.write_text(json.dumps(data))

            worker.wait.side_effect = finish
            exec(cells['generate'], env)
            exec(cells['generate'], env)
            launcher.Popen.assert_called_once()
            for _ in range(2):
                exec(cells['backup'], env)
            self.assertEqual(len(list(run.parent.glob('*.zip'))), 2)
            path.with_suffix('.json.tmp').write_text('partial')
            with self.assertRaises(RuntimeError):
                exec(cells['generate'], env)
            self.assertEqual(json.loads(path.read_text()), data)
