"""Offline checks for the December 30 DFL experiment. No model or probe required."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j01_dfl_report as dfl


class DflReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.key = dfl.load(dfl.ROOT)

    def test_archive(self):
        result = dfl.report()
        self.assertEqual(result['archive_sha256'], self.key)
        counts = result['transitions']
        self.assertEqual((counts['recovered_fp16'], counts['newly_lost_fp16']), (6, 6))
        self.assertEqual((counts['mixed_to_dfl']['lost'], counts['mixed_to_dfl']['gained']), (8, 7))
        self.assertEqual(result['controls']['ort']['score_changed']['elements'], 0)
        self.assertEqual(result['controls']['trt']['crossed'], dict(images=106, elements=316))
        self.assertEqual(result['droid']['agreement']['bottle']['lost'], 1)
        self.assertEqual(result['droid']['timing']['dfl']['calls'], 1848)
        self.assertIsNone(result['profiles']['fp16']['reformat_count'])
        self.assertEqual(result['profiles']['mixed']['reformat_count'], 61)
        self.assertEqual(result['profiles']['dfl']['reformat_count'], 59)
        self.assertAlmostEqual(result['profiles']['dfl']['dfl_conv_ms'], .0244864)

    def test_rebuild_control(self):
        result = dfl.rebuild_check(self.data, self.data['metrics'])
        self.assertEqual(result['controls']['dfl']['score_changed']['elements'], 0)
        self.assertEqual(result['transitions']['lost'], 1)
        self.assertEqual(result['transitions']['gained'], 1)
        broken = deepcopy(self.data)
        broken['j01-rebuilt-control']['mixed']['rows'][0]['id'] = -1
        with self.assertRaises(ValueError):
            dfl.rebuild_check(broken, self.data['metrics'])

    def test_profile_accounting(self):
        for field, wrong in [('median_of_run_means_ms', '1'), ('percentage_2', '3'),
                             ('averageMs_1', '-1'), ('medianMs_3', 'NaN'), ('index', '99')]:
            layers = deepcopy(self.data['j01-mixed-layers'])
            layers[0][field] = wrong
            self.assertRaises(ValueError, dfl.profile, self.data['j01-mixed-profile'], layers)
        for field, wrong in [('positive_entries', 1), ('reformat_type_pct', 0), ('timed_count', 0)]:
            runs = deepcopy(self.data['j01-mixed-profile'])
            runs[1][field] = wrong
            self.assertRaises(ValueError, dfl.profile, runs, self.data['j01-mixed-layers'])

    def test_reject_reused_raw_times(self):
        runs = deepcopy(self.data['j01-dfl-profile'])
        runs[1]['files']['times-2.json'] = runs[0]['files']['times-1.json']
        with self.assertRaisesRegex(ValueError, 'reused raw'):
            dfl.profile(runs, self.data['j01-dfl-layers'])

    def test_negative_control_inputs_and_outputs(self):
        for key in ('model', 'image', 'summary', 'operators'):
            data = deepcopy(self.data)
            trial = data['j01-dfl-control']['trt']
            if key == 'model':
                trial['models'].reverse()
            elif key == 'image':
                trial['rows'][0]['id'] = 0
            elif key == 'summary':
                trial['summary']['crossed']['elements'] += 1
            else:
                data['j01-ptq-restore']['after']['operators']['QuantizeLinear'] += 1
            self.assertRaises(ValueError, dfl.controls, data, data['metrics'])

    def test_paired_and_droid(self):
        pairs = deepcopy(self.data['j01-ptq-pairs'])
        pairs['summary']['mixed_to_candidate']['all']['lost'] -= 1
        self.assertRaises(ValueError, dfl.quality, pairs, self.data['metrics'])
        data = deepcopy(self.data['j01-dfl-droid'])
        data['rows'][0]['id'] = '0000000000000000'
        with self.assertRaisesRegex(ValueError, 'DROID baseline'):
            dfl.droid(data, self.data['droid'])
        data['trials'][0]['times_ns'].pop()
        with self.assertRaisesRegex(ValueError, 'durations'):
            dfl.droid(data, self.data['droid'])

    def test_archive_binding(self):
        # A plausible positive sample count cannot be recovered from the CSV.
        with patch.object(dfl, 'load', return_value=(self.data, '0'*64)):
            with self.assertRaisesRegex(ValueError, 'evidence changed'):
                dfl.report()


if __name__ == '__main__':
    unittest.main()
