from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'tools'))
from j04_union_bench import summarize, union, verify_consistency

STRONG = [39, .3, 0, 0, 40, 40]
WEAK = [39, .1, 0, 0, 15, 20]
CROP = [39, .95, 70, 10, 80, 20]


class Conditional(unittest.TestCase):
    def test_all_choices_match(self):
        choices = [STRONG, WEAK, [41, .8, 0, 0, 12, 15], [39, .299, 0, 0, 16, 16],
                   [39, .099, 0, 0, 4, 20], [39, .28, 0, 0, 3, 20]]
        for flags in product((False, True), repeat=len(choices)):
            boxes = [x for x,keep in zip(choices, flags) if keep]
            for crop in ([], [CROP]):
                calls = []
                a = union(boxes, lambda:crop, False)
                b = union(boxes, lambda:calls.append(True) or crop, True)
                self.assertEqual(a[:2], b[:2])
                self.assertEqual(bool(calls), not (flags[0] or flags[1] or flags[5]))
                self.assertEqual(len(calls), int(b[2]))

    def test_weak_wins_even_if_crop_more_confident(self):
        self.assertEqual(union([WEAK], lambda:self.fail('expensive path'), True), ([], WEAK, False))

    def test_frozen_run(self):
        data = json.loads((PROJECT/'evidence/2026-12-30/j04-union.json').read_bytes())
        verify_consistency(data)
        self.assertEqual(summarize(data['trials']), data['summary'])
        data['trials'][1]['calls'] += 1
        with self.assertRaises(ValueError):
            summarize(data['trials'])

    def test_changed_energy_or_output(self):
        data = json.loads((PROJECT/'evidence/2026-12-30/j04-union.json').read_bytes())
        rows = data['trials']
        rows[1]['joules'] += .1
        with self.assertRaises(ValueError):
            summarize(rows)
        rows[1]['union_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'union changed'):
            summarize(rows)

    def test_recover_measured_source(self):
        source = (PROJECT/'tools/j04_union_bench.py').read_bytes().replace(b'\r\n', b'\n')
        original, removed = re.subn(rb'(?ms)^ *# J04 VERIFY BEGIN\n.*?^ *# J04 VERIFY END\n', b'', source)
        self.assertEqual(removed, 2)
        data = json.loads((PROJECT/'evidence/2026-12-30/j04-union.json').read_bytes())
        self.assertEqual(sha256(original).hexdigest(), data['sources']['j04_union_bench.py'])

    def test_clip_identity_and_power_reuse(self):
        data = json.loads((PROJECT/'evidence/2026-12-30/j04-union.json').read_bytes())
        # Change both B rows while keeping all aggregate counts intact.
        bad = deepcopy(data)
        for row in bad['trials'][1:3]:
            row['by_clip'][0][1] -= 1
            row['by_clip'][1][1] += 1
        with self.assertRaisesRegex(ValueError, 'clip coverage'):
            verify_consistency(bad)
        bad = deepcopy(data)
        bad['trials'][2] = bad['trials'][1]
        with self.assertRaisesRegex(ValueError, 'reused power'):
            verify_consistency(bad)
        data['reference'] = 'a'*64
        for row in data['trials']:
            row['union_sha256'] = data['reference']
        with self.assertRaisesRegex(ValueError, 'frozen union'):
            verify_consistency(data)

    def test_integer_times_and_counts(self):
        data = json.loads((PROJECT/'evidence/2026-12-30/j04-union.json').read_bytes())
        for key, value in [('p50_ns', True), ('p99_ns', 24000000.5), ('cpu_ns', -1),
                           ('frames', 3069.0), ('calls', 3069.0), ('elapsed_ns', False)]:
            bad = deepcopy(data)
            bad['trials'][0][key] = value
            with self.assertRaisesRegex(ValueError, 'invalid '+key):
                verify_consistency(bad)
        data['trials'][1]['power'][0][0] = .5
        with self.assertRaisesRegex(ValueError, 'integer ns'):
            verify_consistency(data)

    def test_nearest_rank_minimum(self):
        data = json.loads((PROJECT/'evidence/2026-12-30/j04-union.json').read_bytes())
        row = data['trials'][0]
        # 3,069 frames imply one-based ranks 1,535, 2,916 and 3,039.
        row.update(p50_ns=10, p95_ns=20, p99_ns=30,
                   elapsed_ns=1381*10 + 123*20 + 31*30)
        row['cpu_ns'] = 2*row['elapsed_ns']
        verify_consistency(data)
        row['elapsed_ns'] -= 1
        with self.assertRaisesRegex(ValueError, 'latency exceeds'):
            verify_consistency(data)


if __name__ == '__main__':
    unittest.main()
