"""RGB-D contract and scheduled execution, no GPU needed."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from j12_map import Pair, Surface, center_roi
from j09_board import Board, PROFILES, Scheduler


class TestMap(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((8, 8), 6250, np.uint16)
        self.pair = Pair(self.raw, 0, 5000, True, 1, 20000)

    def test_units_and_ownership(self):
        self.raw[0, :2] = [0, 65535]
        row = Surface().step(0, self.raw.shape, self.pair)
        self.raw[:] = 0
        self.assertTrue(row['valid'])
        self.assertFalse(row['map_m'].flags.writeable)
        self.assertEqual(row['valid_pixels'], 62)
        np.testing.assert_equal(row['map_m'][0, :3], [0., 0., 1.25])
        self.assertEqual(row['center']['depth_m'], 1.25)

    def test_fail_closed(self):
        for error, args in [
            ('NO_SENSOR', None), ('BAD_DEPTH', dict(raw=self.raw[:1])),
            ('BAD_DEPTH', dict(raw=self.raw.astype(float))), ('BAD_SCALE', dict(units_per_m=0)),
            ('NO_DEPTH', dict(raw=np.zeros_like(self.raw))), ('FRAME_MISMATCH', dict(frame_id=1)),
            ('UNREGISTERED', dict(registered=False)), ('MISSING_TIMESTAMP', dict(depth_us=None)),
            ('SKEW', dict(depth_us=20001)), ('SKEW', dict(depth_us=50000, matched_by_manifest=True))
        ]:
            row = Surface().step(0, self.raw.shape, None if args is None else replace(self.pair, **args))
            self.assertEqual((row['reason'], row['map_m'], row['targets']), (error, None, []))

    def test_monotonic(self):
        s = Surface()
        self.assertTrue(s.step(0, self.raw.shape, self.pair)['valid'])
        self.assertEqual(s.step(0, self.raw.shape, self.pair)['reason'], 'STALE_FRAME')
        self.assertEqual(s.step(1, self.raw.shape, replace(self.pair, frame_id=1))['reason'], 'REPEATED_SAMPLE')
        self.assertEqual(s.step(2, self.raw.shape, None)['reason'], 'NO_SENSOR')

    def test_detection(self):
        self.raw[:4, :4] = 0
        pair = replace(self.pair, matched_by_manifest=True, color_us=None, depth_us=None)
        boxes = [[1, 2, .6, 0, 0, 4, 4], [3, 1, .7, 4, 4, 8, 8]]
        a, b = Surface().step(0, self.raw.shape, pair, boxes)['targets']
        self.assertEqual((a['valid'], a['depth_m'], a['roi']), (False, None, [1, 1, 3, 3]))
        self.assertEqual(b['near_m'], 1.25)
        self.assertRaises(ValueError, center_roi, [-1, 0, 4, 4], (8, 8))

    def test_no_reuse(self):
        runner = Board('object_depth', lambda _: [[1, 2, .8, 0, 0, 4, 4]])
        plan = Scheduler(runner.periods, 'spread', 30, dict.fromkeys(runner.periods, 1))
        bgr = np.zeros((8, 8, 3), np.uint8)
        first, _ = runner.step(plan, bgr, 0, 0, self.pair)
        second, _ = runner.step(plan, bgr, 1, 0, None)
        self.assertEqual(first['depth']['targets'][0]['depth_m'], 1.25)
        self.assertEqual(second['depth']['targets'], [])
        self.assertEqual(len(second['detect']), 1)

    def test_cost_pressure_and_accounting(self):
        for profile in PROFILES.values():
            self.assertEqual(profile['depth'], 1)
            for policy in ('spread', 'burst'):
                plan = Scheduler(profile, policy, 30, dict.fromkeys(profile, 18000000))
                done = []
                for i in range(24):
                    plan.issue(i)
                    elapsed = plan.tick(i)
                    while True:
                        request = plan.take(elapsed)
                        if request is None:
                            break
                        t, rel, deadline = request
                        self.assertTrue(rel <= i < rel+profile[t])
                        self.assertEqual(deadline, plan.tick(rel+profile[t]))
                        plan.record(t, 18000000)
                        elapsed += 18000000
                        done.append((t, rel))
                self.assertCountEqual(done, [(k, i) for k, p in profile.items() for i in range(0, 24, p)])
                self.assertFalse(plan.pending)
                self.assertRaises(ValueError, plan.issue, 0)

    def test_immediate_delivery(self):
        class Seg:
            def reset(self):
                pass

            def step(self, task, image, seq):
                self.before_segment = delivered.copy()
                return dict(count=0)
        seg = Seg()
        delivered = []
        runner = Board('workcell', lambda _: [], seg)
        plan = Scheduler(runner.periods, 'burst', 30, dict.fromkeys(runner.periods, 1))
        im = np.zeros((8, 8, 3), np.uint8)
        runner.step(plan, im, 0, 0, self.pair, lambda i, t, row: delivered.append((i, t)))
        self.assertEqual(seg.before_segment, [(0, 'detect'), (0, 'depth')])
        self.assertEqual(delivered[-1], (0, 'segment'))


if __name__ == '__main__':
    unittest.main()
