"""J01 tool fixtures on synthetic records: they prove accounting, not model accuracy."""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'tools'))
try:
    import numpy as np
    from j01_compare import compare, match_consistency, score_truth
    from j01_stats import analyze, nearest_rank
    from yolo_reference import sha_bytes
except ImportError as error:  # hosts without numpy/opencv report a skip, not a pass
    print(f'SKIP: {error}')
    raise SystemExit(77)

MS = 1_000_000


def rows(latencies_ms, generation=1, first_id=1, start=1_000 * MS):
    out = []
    for n, latency in enumerate(latencies_ms):
        completed = start + n * 100 * MS
        out.append({'generation': generation, 'frame_id': first_id + n, 'sequence': first_id + n,
                    'host_dq_ns': completed - int(latency * MS), 'completed_mono_ns': completed, 'detections': []})
    return out


class StatsTest(unittest.TestCase):
    def run_analysis(self, records, **overrides):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            summary = {'published_results': len(records), 'completed_inferences': len(records),
                       'stale_or_stopped_results': 0, 'submitted': len(records), 'failure': '',
                       'started_mono_ns': 0} | overrides
            (root / 'summary.json').write_text(json.dumps(summary))
            (root / 'detections.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
            (root / 'events.jsonl').write_text('{"mono_ns":0}\n')
            (root / 'health.csv').write_text('mono_ns\n')
            return analyze(root, warmup_s=0, seconds=2)

    def test_nearest_rank_boundaries(self):
        values = list(range(1, 21))
        self.assertEqual((nearest_rank(values, .5), nearest_rank(values, .95), nearest_rank(values, .99)), (10, 19, 20))
        self.assertEqual(nearest_rank([7], .99), 7)
        self.assertEqual(nearest_rank([], .5), 'NA')

    def test_empty_input_is_na_not_zero(self):
        report = self.run_analysis([])
        self.assertEqual((report['full']['n'], report['full']['p95_ms']), (0, 'NA'))

    def test_single_and_empty_detection_count_as_success(self):
        report = self.run_analysis(rows([8]))
        self.assertEqual((report['full']['n'], report['full']['p99_ms'], report['full']['empty_results']), (1, 8, 1))

    def test_longest_gap_includes_window_edges(self):
        report = self.run_analysis(rows([8] * 20))
        # Last completion at 2900 ms; window [1000, 3000) ms has a 100 ms tail.
        self.assertEqual((report['steady']['n'], report['steady']['longest_gap_ms']), (20, 100.0))

    def test_reconnect_allows_sequence_reset_only_with_new_generation(self):
        records = rows([5] * 3) + rows([5] * 2, generation=2, first_id=1, start=2_000 * MS)
        report = self.run_analysis(records)
        self.assertEqual((report['integrity_errors'], report['generations']), ([], [1, 2]))

    def assert_error(self, records, text, **overrides):
        errors = self.run_analysis(records, **overrides)['integrity_errors']
        self.assertTrue(any(text in e for e in errors), errors)

    def test_integrity_violations(self):
        base = rows([5] * 3)
        self.assert_error(base + [base[-1]], 'duplicate')
        self.assert_error([base[0], base[2], base[1]], 'out of order')
        self.assert_error(rows([-1]), 'negative duration')
        self.assert_error(base, 'published_results=4 but 3 rows', published_results=4)
        self.assert_error(base, 'completed != published + stale', completed_inferences=4)
        self.assert_error(rows([5], generation=2) + rows([5], first_id=9, start=5_000 * MS), 'old generation')


class CompareTest(unittest.TestCase):
    def test_matching_is_one_to_one_and_class_aware(self):
        ref = [[0, 41, .9, 0, 0, 10, 10], [1, 41, .8, 0, 0, 10, 10]]
        matched, unmatched, extra = match_consistency(ref, [[0, 41, .9, 0, 0, 10, 10], [2, 39, .8, 0, 0, 10, 10]])
        self.assertEqual((matched, len(unmatched), len(extra)), (1, 1, 1))

    def test_truth_scoring_ignores_crowd_and_counts_duplicates_as_fp(self):
        truth = [{'class_id': 41, 'bbox': [0, 0, 10, 10], 'crowd': False},
                 {'class_id': 41, 'bbox': [20, 20, 30, 30], 'crowd': True}]
        boxes = [[0, 41, .9, 0, 0, 10, 10], [1, 41, .8, 0, 0, 10, 10], [2, 41, .7, 20, 20, 30, 30]]
        self.assertEqual(score_truth(boxes, truth), {'tp': 1, 'fp': 1, 'fn': 0, 'ignored': 1})

    def test_changed_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            (root / 'corpus').mkdir()
            (root / 'corpus' / '1.u8').write_bytes(b'changed')
            (root / 'corpus' / '1.rgb').write_bytes(b'rgb')
            (root / 'input-manifest.json').write_text(json.dumps({'records': [
                {'image_id': 1, 'u8_sha256': sha_bytes(b'original'), 'rgb_sha256': sha_bytes(b'rgb')}]}))
            (root / 'truth.json').write_text('{"1": {}}')
            with self.assertRaisesRegex(ValueError, 'INPUT_HASH_MISMATCH'):
                compare(root, [('a', root)], root / 'out')

    def test_missing_result_does_not_shrink_denominator(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            (root / 'corpus').mkdir()
            (root / 'corpus' / '1.u8').write_bytes(b'u')
            (root / 'corpus' / '1.rgb').write_bytes(b'r')
            (root / 'input-manifest.json').write_text(json.dumps({'records': [
                {'image_id': 1, 'u8_sha256': sha_bytes(b'u'), 'rgb_sha256': sha_bytes(b'r')}]}))
            (root / 'truth.json').write_text('{"1": {}}')
            (root / 'detections.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError, 'RESULT_SET_MISMATCH'):
                compare(root, [('a', root)], root / 'out')


if __name__ == '__main__':
    unittest.main()
