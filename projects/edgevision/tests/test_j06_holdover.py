from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'tools'))
from j06_holdover import DIGEST, capture, settings, wait_probe
from j06_holdover_report import compare, gaps, renewal_gaps, trial
from j06_serial import sha


class Coverage(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((PROJECT/'evidence/2026-12-30/j06-holdover.json').read_bytes())
        self.rows = self.data['trials']

    def test_startup_is_not_an_interruption(self):
        self.assertEqual(gaps([False, False, True, False, True, False, False]),
                         dict(before=2, after=3, longest=2, interruptions=2))
        with self.assertRaises(ValueError):
            gaps([False])

    def test_frozen(self):
        self.assertEqual(compare(self.rows), self.data['groups'])
        self.assertEqual(settings('V1')['steady'], 900)
        with self.assertRaises(ValueError):
            settings('bad')

    def test_frozen_batches(self):
        for path in (PROJECT/'evidence/2026-12-30').glob('j06-holdover*.json'):
            with self.subTest(path=path):
                report = json.loads(path.read_bytes())
                self.assertEqual(compare(report['trials']), report['groups'])
                if report['trials'][0]['run']['probe_sha256'] == DIGEST:
                    self.assertEqual(report['renewal_index_gaps'], renewal_gaps(report['trials']))

    def test_probe_version_is_batch_wide(self):
        self.rows[1]['run']['probe_sha256'] = DIGEST
        with self.assertRaisesRegex(ValueError, 'mixed probes'):
            compare(self.rows)
        for row in self.rows:
            row['run']['probe_sha256'] = DIGEST
        self.assertEqual(compare(self.rows), self.data['groups'])
        for row in self.rows:
            row['run']['probe_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'probes'):
            compare(self.rows)

    def test_no_duplicate(self):
        self.rows[0]['run']['log_sha256'] = self.rows[1]['run']['log_sha256']
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            compare(self.rows)

    def test_missing_generation(self):
        self.rows[-1]['windows'].pop()
        with self.assertRaisesRegex(ValueError, 'session changes'):
            compare(self.rows)

    def test_old_index_not_recovery(self):
        self.rows[-1]['windows'][1]['first_index'] = 0
        with self.assertRaisesRegex(ValueError, 'renewal'):
            compare(self.rows)

    def test_renewal_is_separate_from_session_totals(self):
        self.assertEqual(renewal_gaps(self.rows), {'lease-A': 1, 'lease-B': 1})
        self.assertEqual(self.rows[-1]['imu']['sample_index_gaps'], 0)
        a, b = self.rows[-1]['windows']
        b['first_index'] = a['last_index']
        with self.assertRaisesRegex(ValueError, 'renewal'):
            compare(self.rows)

    def test_uint32_wrap_inside_session_and_at_renewal(self):
        a, b = self.rows[-1]['windows']
        for new_last in (100, 0xffffffff):
            offset = new_last-a['last_index']
            for w in (a, b):
                for k in ('first_index', 'last_index'):
                    w[k] = (w[k]+offset) & 0xffffffff
            self.assertEqual(compare(self.rows), self.data['groups'])
            self.assertEqual(renewal_gaps(self.rows)['lease-B'], 1)

    def test_index_conservation(self):
        window = self.rows[0]['windows'][0]
        window['last_index'] += 1
        with self.assertRaisesRegex(ValueError, 'index gaps'):
            compare(self.rows)
        self.rows[0]['imu']['sample_index_gaps'] += 1
        self.assertEqual(compare(self.rows), self.data['groups'])
        window['last_index'] = -1
        with self.assertRaisesRegex(ValueError, 'uint32'):
            compare(self.rows)

    def test_invalid_session_times(self):
        window = self.rows[0]['windows'][0]
        for key, value in [('hello_to_ack_ms', -1), ('hello_to_assoc_ms', -1),
                           ('hello_to_assoc_ms', 70000), ('first_to_third_us', -1),
                           ('first_to_third_us', sum(window['first_three_intervals_us'][:2])-1),
                           ('hello_to_assoc_ms', 100), ('hello_ms', 20000)]:
            with self.subTest(key=key, value=value), patch.dict(window, {key: value}):
                with self.assertRaises(ValueError):
                    compare(self.rows)

    def test_lease_timeline(self):
        a, b = self.rows[-1]['windows']
        for key, value in [('hello_ms', a['hello_ms']+10),
                           ('generation', a['generation']+2),
                           ('gap_since_previous_t1_us', 2000000),
                           ('gap_since_previous_t1_us', 20000000)]:
            with self.subTest(key=key), patch.dict(b, {key: value}):
                with self.assertRaises(ValueError):
                    compare(self.rows)

    def test_bad_steady(self):
        self.rows[1]['windows'][0]['steady_max_us'] = 1100000
        with self.assertRaisesRegex(ValueError, 'cadence'):
            compare(self.rows)

    def test_do_not_drop_missing_from_denominator(self):
        self.rows[0]['windows'][0]['after'] = 0
        with self.assertRaisesRegex(ValueError, 'counts'):
            compare(self.rows)

    def test_impossible_interruption_counts(self):
        self.rows[0]['windows'][0]['longest'] = 0
        with self.assertRaisesRegex(ValueError, 'counts'):
            compare(self.rows)


class ProbeCleanup(unittest.TestCase):
    def test_timeout_then_kill(self):
        child = Mock(returncode=None, args=['probe'])
        child.wait.side_effect = [subprocess.TimeoutExpired(child.args, 2), -9]
        with patch.object(os, 'wait4', create=True, return_value=(0, 0, None)), \
                patch.object(os, 'WNOHANG', 1, create=True):
            with self.assertRaises(subprocess.TimeoutExpired):
                wait_probe(child, 0)
        child.terminate.assert_called_once_with()
        child.kill.assert_called_once_with()
        self.assertEqual(child.wait.call_count, 2)

    def test_interrupt_preserves_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with patch('j06_holdover.subprocess.Popen', return_value=Mock(returncode=None)) as popen, \
                    patch.object(os, 'wait4', create=True, side_effect=KeyboardInterrupt), \
                    patch.object(os, 'WNOHANG', 1, create=True):
                with self.assertRaises(KeyboardInterrupt):
                    capture(['probe'], folder, settings('U1'))
                popen.return_value.terminate.assert_called_once_with()
            failure = json.loads((folder/'failure.json').read_bytes())
            self.assertEqual(failure['error'], 'KeyboardInterrupt')
            self.assertEqual(failure['digests'], {k: sha(folder/k)
                             for k in ('board.jsonl', 'board.stderr')})
            self.assertFalse((folder/'run.json').exists())
            with self.assertRaisesRegex(ValueError, 'failed probe'):
                trial(folder)

    def test_probe_wait_and_usage(self):
        if hasattr(os, 'wait4'):
            child = subprocess.Popen([sys.executable, '-B', '-c', 'pass'])
            usage = wait_probe(child, 5)
            self.assertGreater(usage.ru_maxrss, 0)
        else:
            child = Mock(returncode=None, pid=1)
            expected = object()
            with patch.object(os, 'wait4', create=True, return_value=(1, 0, expected)), \
                    patch.object(os, 'WNOHANG', 1, create=True):
                self.assertIs(wait_probe(child, 5), expected)
            child.terminate.assert_not_called()
        self.assertEqual(child.returncode, 0)


if __name__ == '__main__':
    unittest.main()
