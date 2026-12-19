"""Serial queue failure/recovery and immutable-plan contracts."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'src'))
import route1_serial as serial
from aviation_tsfm.data import read_json, write_json


class QueueTests(unittest.TestCase):
    def test_nine_jobs_share_data_and_768_embedding(self):
        queue = read_json(ROOT/'configs/route1_serial_768.json')
        with tempfile.TemporaryDirectory() as tmp:
            jobs = serial.plan(queue, Path(tmp))['jobs']
            self.assertEqual(len(jobs), 9)
            self.assertEqual({j['config']['model']['backbone'] for j in jobs}, {'dw', 'mlp', 'transformer'})
            for job in jobs:
                self.assertEqual(job['config']['data'], jobs[0]['config']['data'])
                self.assertEqual(job['config']['model']['d_model'], 768)

    def test_failure_stops_queue_then_resumes_and_skips_completed_jobs(self):
        queue = read_json(ROOT/'configs/route1_serial_768.json'); queue['jobs'] = queue['jobs'][:2]
        calls = []
        class Process:
            pid = 1234
            def __init__(self, command, **kwargs):
                calls.append(command)
                out = Path(command[command.index('--output')+1]); out.mkdir(parents=True)
                (out/'last.pt').write_bytes(b'checkpoint')
                self.returncode = 1 if len(calls) == 1 else 0
                if not self.returncode:
                    (out/'best.pt').write_bytes(b'checkpoint')
                    write_json(out/'result.json', {'status': 'complete', 'best_validation_mde_m': 1.})
            def poll(self): return self.returncode
        with tempfile.TemporaryDirectory() as tmp, patch.object(serial.subprocess, 'Popen', Process):
            output = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, 'exited 1'):
                serial.execute(queue, output, run=True)
            state = read_json(output/'status.json')
            self.assertEqual(len(calls), 1)
            self.assertEqual(state['status'], 'failed')
            state = serial.execute(queue, output, run=True)
            self.assertEqual(state['status'], 'complete')
            self.assertIn('--resume', calls[1])
            self.assertEqual(len(calls), 3)
            serial.execute(queue, output, run=True)
            self.assertEqual(len(calls), 3)
            queue['jobs'][0]['overrides']['training'] = {'learning_rate': .5}
            with self.assertRaisesRegex(ValueError, 'changed'):
                serial.execute(queue, output, run=True)


if __name__ == '__main__': unittest.main()
