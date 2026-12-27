"""Offline checks for original-scale RoboReward scoring. All samples are synthetic."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import j13_ratings as ratings


def rows(field, values):
    return [{'sample_id': str(i), field: value} for i, value in enumerate(values)]


class RatingsTest(unittest.TestCase):
    def test_join_by_id_matrix_orientation_and_denominators(self):
        ref = rows('reward', [1, 1, 2, 3, 4, 5, 5])
        pred = rows('prediction', [1, 'UNKNOWN', 5, 2, 4, 1, 'UNKNOWN'])
        report = ratings.evaluate(ref, reversed(pred))
        self.assertEqual(report['levels'], [1, 2, 3, 4, 5])
        self.assertEqual(report['confusion_matrix'], [
            [1, 0, 0, 0, 0], [0, 0, 0, 0, 1], [0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0], [1, 0, 0, 0, 0]])
        self.assertEqual(report['support_by_reward'], [2, 1, 1, 1, 2])
        self.assertEqual(report['abstentions_by_reward'], [1, 0, 0, 0, 1])
        for key, expected in dict(total=7, answered=5, abstained=2, correct=2, absolute_error_sum=8,
                                  coverage=5/7, answered_mae=8/5, answered_accuracy=2/5,
                                  overall_accuracy=2/7, all_abstained=False).items():
            self.assertEqual(report[key], expected, key)

    def test_all_abstentions_have_no_answered_metrics(self):
        report = ratings.evaluate(rows('reward', [1, 3, 3]), rows('prediction', ['UNKNOWN'] * 3))
        self.assertTrue(report['all_abstained'])
        self.assertEqual(report['answered'], 0)
        self.assertEqual(report['coverage'], 0)
        self.assertEqual(report['overall_accuracy'], 0)
        self.assertEqual(report['answered_mae'], 'NA')
        self.assertEqual(report['answered_accuracy'], 'NA')
        self.assertEqual(report['confusion_matrix'], [[0] * 5] * 5)
        self.assertEqual(report['abstentions_by_reward'], [1, 0, 2, 0, 0])

    def test_full_coverage_maximum_error(self):
        report = ratings.evaluate(rows('reward', [1, 5]), rows('prediction', [5, 1]))
        self.assertEqual(report['answered_mae'], 4)
        self.assertEqual(report['coverage'], 1)
        self.assertEqual(report['answered_accuracy'], 0)

    def test_missing_extra_duplicate_and_empty_inputs(self):
        ref, pred = rows('reward', [2, 3]), rows('prediction', [1, 2])
        for a, b in [(ref, []), ([], pred), ([], []), (ref, pred[:1]), (ref[:1], pred),
                     (ref, pred + pred), (ref + ref, pred),
                     (ref, [pred[0], dict(pred[1], sample_id='other')])]:
            with self.subTest(reference=a, predictions=b), self.assertRaises(ValueError):
                ratings.evaluate(a, b)

    def test_strict_integer_scale_and_unknown_only_on_predictions(self):
        ref, pred = rows('reward', [1]), rows('prediction', [1])
        for value in (True, False, 0, 6, -1, '1', 1.0, None, 'unknown', {}, []):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    ratings.evaluate(rows('reward', [value]), pred)
                with self.assertRaises(ValueError):
                    ratings.evaluate(ref, rows('prediction', [value]))
        with self.assertRaises(ValueError):
            ratings.evaluate(rows('reward', ['UNKNOWN']), pred)

    def test_reject_bad_ids_malformed_records_and_leaked_truth(self):
        ref, pred = rows('reward', [1]), rows('prediction', [1])
        for value in (True, 1, '', '  ', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ratings.evaluate([dict(ref[0], sample_id=value)], [dict(pred[0], sample_id=value)])
        for row in (None, [], {}, {'sample_id': '0'}, dict(pred[0], reward=1)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                ratings.evaluate(ref, [row])

    def test_bad_json_duplicate_key_and_blank_line_never_publish_report(self):
        with tempfile.TemporaryDirectory() as temp:
            ref, pred, out = (Path(temp) / name for name in ('ref.jsonl', 'pred.jsonl', 'result.json'))
            ref.write_text('{"sample_id":"a","reward":3}\n', encoding='utf-8')
            for invalid in ('oops', '{"sample_id":"a","prediction":2,"prediction":3}',
                            '{"sample_id":"a","prediction":3}\n\n'):
                pred.write_text(invalid, encoding='utf-8')
                with self.assertRaises(ValueError):
                    ratings.run(ref, pred, out)
                self.assertFalse(out.exists())

    def test_cli_hashes_original_bytes_and_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            ref, pred, out = (Path(temp) / name for name in ('ref.jsonl', 'pred.jsonl', 'result.json'))
            ref.write_bytes(b'\xef\xbb\xbf{"sample_id":"a","reward":3}\r\n')
            pred.write_bytes(b'{"sample_id":"a","prediction":3}\n')
            args = [sys.executable, '-B', ratings.__file__, '--reference', str(ref),
                    '--predictions', str(pred), '--out', str(out)]
            result = subprocess.run(args, check=True, capture_output=True)
            report = json.loads(out.read_bytes())
            self.assertEqual(json.loads(result.stdout), report)
            self.assertEqual(report['overall_accuracy'], 1)
            for name, path in [('reference', ref), ('predictions', pred)]:
                self.assertEqual(report['input_sha256'][name], hashlib.sha256(path.read_bytes()).hexdigest())
            out.write_bytes(b'previous')
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertEqual(out.read_bytes(), b'previous')


if __name__ == '__main__':
    unittest.main()
