"""Test rail integration and binding of propagated boxes to task evidence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import j09_power
import j09_task_replay


class PowerTests(unittest.TestCase):
    def test_window_clipping(self):
        # Linear ramp 1 to 4 W, integrating its middle 100 ms gives 0.25 J.
        values = [(-100000000, 1000, 1000), (200000000, 2000, 2000)]
        result = j09_power.integrate(values, 100000000, 5)
        self.assertAlmostEqual(result['mean_w'], 2.5)
        self.assertAlmostEqual(result['joules'], .25)
        self.assertAlmostEqual(result['mj_per_on_time'], 50)
        self.assertIsNone(j09_power.integrate(values, 100000000, 0)['mj_per_on_time'])

    def test_fail_closed(self):
        for last in [(9, 5000, 1000), (300000001, 5000, 1000), (10, 0, 1000), (10, 5000, -1)]:
            with self.assertRaises(ValueError):
                j09_power.integrate([(0, 5000, 1000), last], 10, 1)

    def test_exact_rail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            zone = root/'hwmon3'
            zone.mkdir()
            (zone/'name').write_text('ina3221')
            (zone/'in3_label').write_text('VDD_IN')
            self.assertEqual(j09_power.rails(root), (zone/'in3_input', zone/'curr3_input'))
            (zone/'in1_label').write_text('VDD_IN')
            with self.assertRaises(ValueError):
                j09_power.rails(root)

    def test_source_binding(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'frames.jsonl'
            meta = {'clip': dict(frames=2, penultimate_gap=True)}
            observations = {('clip', i): (reason, [(41, [2,2,9,9])])
                            for i, reason in enumerate(['full','track'])}
            stats = j09_task_replay.emit(observations, meta, path)
            self.assertEqual(stats['frames'], 2)
            a,b = map(json.loads, path.read_bytes().splitlines())
            self.assertEqual((a['source'], b['source'], b['t_ns']), ('yolo','lk',200000000))
            self.assertEqual(a['tracks'][0]['track_id'], b['tracks'][0]['track_id'])
            self.assertIsNone(b['tracks'][0]['score'])


if __name__ == '__main__':
    unittest.main()
