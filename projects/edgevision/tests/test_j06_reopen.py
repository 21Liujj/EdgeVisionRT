import json
from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'tools'))
from j06_reopen import aggregate, verify


class Reopen(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((PROJECT/'evidence/2026-12-30/j06-reopen.json').read_text())
        self.rows = self.data['trials']

    def test_interleaved(self):
        groups = verify(self.data)
        self.assertEqual([groups[k]['median']['hello_to_assoc_ms'] for k in 'AB'], [2086, 453])
        self.assertEqual([groups[k]['clean_startups'] for k in 'AB'], [3, 2])

    def test_no_missing_or_repeated_log(self):
        with self.assertRaises(ValueError):
            aggregate(self.rows[1:])
        self.rows[0]['log_sha256'] = self.rows[2]['log_sha256']
        with self.assertRaises(ValueError):
            aggregate(self.rows)

    def test_no_in_session_errors(self):
        self.rows[-1]['before_first_frame'] = {}
        with self.assertRaisesRegex(ValueError, 'in-session'):
            aggregate(self.rows)

    def test_one_generation(self):
        self.rows[0]['handshakes'] += 1
        with self.assertRaisesRegex(ValueError, 'reset'):
            aggregate(self.rows)

    def test_fourth_request_back_to_normal(self):
        self.rows[1]['first_three_intervals_us'][2] = 200000
        with self.assertRaisesRegex(ValueError, 'cadence'):
            aggregate(self.rows)

    def test_no_overclaim(self):
        self.data['scope'] = 'HARDWARE_RESET'
        with self.assertRaises(ValueError):
            verify(self.data)

    def test_cannot_change_result(self):
        self.data['groups']['B']['accepted'] -= 1
        with self.assertRaisesRegex(ValueError, 'group mismatch'):
            verify(self.data)


if __name__ == '__main__':
    unittest.main()
