import json
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest import mock
import supervise


class SupervisorTests(unittest.TestCase):
    def test_shards_cover_original_batch_boundaries(self):
        all_indices = []
        for start, count, pair in supervise.SHARDS:
            self.assertEqual(start % 8, 0)
            self.assertNotIn('3', pair.split(','))
            all_indices.extend(range(start, start + count))
        self.assertEqual(all_indices, list(range(1452)))

    def test_failed_shard_does_not_trigger_merge_or_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            state = {'status': 'running', 'jobs': {}, 'repeats': {}}
            stop = threading.Event()
            process = types.SimpleNamespace(pid=123, wait=lambda: 1)
            with mock.patch.object(supervise, 'RUNS', Path(directory)), mock.patch.object(supervise, 'STATE', state), mock.patch.object(supervise, 'STOP', stop), mock.patch.object(supervise.subprocess, 'Popen', return_value=process) as popen, mock.patch.object(supervise, 'merge_and_score') as merge:
                with self.assertRaises(RuntimeError):
                    supervise.run_repeat(1)
                self.assertEqual(popen.call_count, 3)
                merge.assert_not_called()
                self.assertTrue(stop.is_set())
                self.assertEqual(len(json.loads((Path(directory) / 'status.json').read_text())['jobs']), 3)

    def test_success_waits_for_three_shards_then_merges(self):
        with tempfile.TemporaryDirectory() as directory:
            state = {'status': 'running', 'jobs': {}, 'repeats': {}}
            process = types.SimpleNamespace(pid=124, wait=lambda: 0)
            with mock.patch.object(supervise, 'RUNS', Path(directory)), mock.patch.object(supervise, 'STATE', state), mock.patch.object(supervise, 'STOP', threading.Event()), mock.patch.object(supervise.subprocess, 'Popen', return_value=process), mock.patch.object(supervise, 'merge_and_score', return_value='merged') as merge:
                self.assertEqual(supervise.run_repeat(1), 'merged')
                merge.assert_called_once_with(1)
                self.assertTrue(all(x['status'] == 'completed' for x in state['jobs'].values()))


if __name__ == '__main__':
    unittest.main()
