"""J01 trtexec export checks using synthetic layer names and timings."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from j01_engine_profile import collect


class EngineProfileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.layers = ['Conv', {'Name': 'Reformatting Copy', 'LayerType': 'Reformat',
                                'Inputs': [], 'Outputs': []}]
        self.profile = [dict(count=71), dict(name='Conv', averageMs=4, medianMs=3, percentage=80),
                        dict(name='Reformatting Copy', averageMs=1, medianMs=1, percentage=20)]
        self.times = [dict(computeMs=i, latencyMs=i + 3, h2dMs=1, d2hMs=2) for i in range(20, 0, -1)]

    def export(self, index=1):
        for kind, data in [('layers', {'Layers': self.layers}), ('profile', self.profile), ('times', self.times)]:
            (self.root / f'{kind}-{index}.json').write_bytes(json.dumps(data).encode())

    def test_runs_keep_timing_and_profile_counts_separate(self):
        for i, mean in enumerate([4, 10, 3], 1):
            self.profile[1]['averageMs'] = mean
            self.export(i)
        runs, rows = collect(self.root, 3)
        self.assertEqual([r['run'] for r in runs], [1, 2, 3])
        self.assertEqual((runs[0]['timed_count'], runs[0]['profiled_count']), (20, 71))
        self.assertEqual(runs[0]['timings']['computeMs'], dict(p50=10, p95=19, p99=20))
        self.assertEqual((runs[0]['positive_entries'], runs[0]['reformat_name_pct']), (2, 20))
        self.assertIsNone(runs[0]['reformat_type_pct'])
        self.assertEqual(rows[1]['type'], 'Reformat')
        self.assertEqual([r['median_of_run_means_ms'] for r in rows], [4, 1])
        self.assertEqual(rows[0]['averageMs_2'], 10)
        self.assertEqual(runs[0]['files'], {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in self.root.glob('*-1.json')})

    def test_reordered_profile_and_changed_engine(self):
        self.export()
        self.profile[1:] = reversed(self.profile[1:])
        self.export(2)
        with self.assertRaisesRegex(ValueError, 'order disagree'):
            collect(self.root, 2)
        self.layers.reverse()
        self.export(2)
        with self.assertRaisesRegex(ValueError, 'layers changed'):
            collect(self.root, 2)

    def test_duplicate_layer_name(self):
        self.layers[1]['Name'] = self.profile[2]['name'] = 'Conv'
        self.export()
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            collect(self.root, 1)

    def test_empty_exports(self):
        with self.assertRaises(ValueError):
            collect(self.root, 0)
        for field in ('layers', 'times', 'profile'):
            with self.subTest(field=field):
                original = getattr(self, field)
                setattr(self, field, [])
                self.export()
                setattr(self, field, original)
                with self.assertRaises(ValueError):
                    collect(self.root, 1)

    def test_invalid_metrics_or_incomplete_coverage(self):
        for row, key, bad in [(self.times[0], 'latencyMs', float('nan')), (self.profile[1], 'averageMs', -1),
                              (self.profile[0], 'count', 0), (self.profile[2], 'percentage', 19)]:
            with self.subTest(key=key):
                original, row[key] = row[key], bad
                self.export()
                row[key] = original
                with self.assertRaises(ValueError):
                    collect(self.root, 1)


if __name__ == '__main__':
    unittest.main()
